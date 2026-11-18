"""실험 기록용 정보 수집: 파라미터 수, 데이터 수, 학습 시간, GPU 환경, 검증 평가 결과."""
import hashlib
import json
import os
import platform
import subprocess
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch


def count_parameters(vlm) -> dict:
    """모듈별 전체·학습 가능 파라미터 수. LoRA가 붙어 있으면 LoRA를 따로 센다."""
    def count(params):
        params = list(params)
        return {"total": sum(p.numel() for p in params),
                "trainable": sum(p.numel() for p in params if p.requires_grad)}

    llm_named = list(vlm.language_model.named_parameters())
    lora = [p for n, p in llm_named if "lora_" in n]
    llm_base = [p for n, p in llm_named if "lora_" not in n]

    result = {
        "vision_encoder": count(vlm.vision_encoder.parameters()),
        "projector": count(vlm.projector.parameters()),
        "language_model": count(llm_base),
        "lora": count(lora),
        "all": count(vlm.parameters()),
    }
    result["trainable_ratio_percent"] = round(100 * result["all"]["trainable"] / result["all"]["total"], 4)
    return result


def count_data(dataset) -> dict:
    """VQADataset(또는 Subset)의 샘플 수와 유형별·출처별 개수."""
    rows = dataset.data if hasattr(dataset, "data") else [dataset.dataset.data[i] for i in dataset.indices]
    return {
        "samples": len(rows),
        "images": len({r.get("image") for r in rows}),   # 보고서 필수 항목: 학습·검증 이미지 수
        "by_type": dict(sorted(Counter(r.get("type") for r in rows).items())),
        "by_source": dict(sorted(Counter(r.get("source") for r in rows).items())),
    }


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def gpu_environment(device: torch.device) -> dict:
    """GPU 이름·개수·메모리, CUDA·드라이버 버전, 주요 라이브러리 버전."""
    env = {
        "device": str(device),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "transformers": _package_version("transformers"),
        "peft": _package_version("peft"),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        env.update({
            "gpu_name": props.name,
            "gpu_count": torch.cuda.device_count(),
            "gpu_memory_gb": round(props.total_memory / 1e9, 1),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "bf16_supported": torch.cuda.is_bf16_supported(),
        })
        try:   # 드라이버 버전은 nvidia-smi에서만 얻을 수 있음
            env["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        except Exception:
            env["driver"] = None
    elif device.type == "mps":
        env.update({"gpu_name": f"Apple {platform.machine()} (MPS)", "gpu_count": 1})
    return env


class TrainingTimer:
    """학습 시간과 최대 GPU 메모리를 잰다. with 블록으로 감싸서 사용."""

    def __init__(self, device: torch.device):
        self.device = device
        self.start = self.end = None

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.end = time.time()
        return False

    def summary(self, epochs_run: int) -> dict:
        elapsed = self.end - self.start
        info = {
            "started_at": datetime.fromtimestamp(self.start).isoformat(timespec="seconds"),
            "finished_at": datetime.fromtimestamp(self.end).isoformat(timespec="seconds"),
            "elapsed_seconds": round(elapsed, 1),
            "elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(elapsed)),
            "seconds_per_epoch": round(elapsed / max(1, epochs_run), 1),
        }
        if self.device.type == "cuda":
            info["peak_memory_allocated_gb"] = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 2)
            info["peak_memory_reserved_gb"] = round(torch.cuda.max_memory_reserved(self.device) / 1e9, 2)
        elif self.device.type == "mps":
            info["mps_driver_memory_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)   # 측정 시점 값
        return info


def build_run_info(experiment, config, vlm, train_dataset, val_dataset, train_loader,
                   trainer, timer, device) -> dict:
    """보고서에 필요한 항목을 한 dict로 모은다."""
    epochs_run = len(trainer.history)
    return {
        "experiment": experiment,
        "parameters": count_parameters(vlm),
        "data": {"train": count_data(train_dataset), "val": count_data(val_dataset)},
        "training": {
            "epochs_planned": config["training"]["epochs"],
            "epochs_run": epochs_run,
            "early_stopped": trainer.early_stopped,
            "best_epoch": trainer.best_epoch,
            "best_val_loss": trainer.best_val_loss,
            "batch_size": train_loader.batch_size,
            "optimizer_steps": len(train_loader) * epochs_run,     # 현재 Trainer는 배치마다 1번 갱신
            "lr": config["optimizer"]["lr"],
            "weight_decay": config["optimizer"]["weight_decay"],
            "warmup_ratio": config["scheduler"]["warmup_ratio"],
            "lora": config.get("lora"),                            # C/D: target_modules, r, lora_alpha
            "history": trainer.history,                            # loss curve
        },
        "time": timer.summary(epochs_run),
        "environment": gpu_environment(device),
    }


def save_run_info(run_info: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run_info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def print_run_summary(run_info: dict):
    """보고서에 옮겨 적기 좋은 요약."""
    p, d, t, tm, env = (run_info["parameters"], run_info["data"], run_info["training"],
                        run_info["time"], run_info["environment"])
    lines = [
        f"[{run_info['experiment']}]",
        f"학습 가능 파라미터: {p['all']['trainable']:,} / 전체 {p['all']['total']:,} ({p['trainable_ratio_percent']}%)",
        f"  - Vision Encoder {p['vision_encoder']['trainable']:,} / {p['vision_encoder']['total']:,}",
        f"  - Projector      {p['projector']['trainable']:,} / {p['projector']['total']:,}",
        f"  - LLM            {p['language_model']['trainable']:,} / {p['language_model']['total']:,}",
        f"  - LoRA           {p['lora']['trainable']:,} / {p['lora']['total']:,}",
        f"데이터: train {d['train']['samples']:,} {d['train']['by_type']} / val {d['val']['samples']:,}",
        f"학습: {t['epochs_run']}/{t['epochs_planned']} epoch, best epoch {t['best_epoch']}, "
        f"batch {t['batch_size']}, steps {t['optimizer_steps']:,}, lr {t['lr']}",
        f"시간: {tm['elapsed_hms']} (epoch당 {tm['seconds_per_epoch']}초)"
        + (f", 최대 GPU 메모리 {tm['peak_memory_allocated_gb']} GB" if "peak_memory_allocated_gb" in tm else ""),
        f"환경: {env.get('gpu_name')} x{env.get('gpu_count')}"
        + (f" {env['gpu_memory_gb']} GB, CUDA {env['cuda']}, driver {env['driver']}" if "cuda" in env else "")
        + f" | torch {env['torch']}, transformers {env['transformers']}, peft {env['peft']}",
    ]
    print("\n".join(lines))


def save_evaluation(output_dir, val_result, *, config, dataset_path, device, batch_size, elapsed_seconds=None):
    """검증 평가 결과를 문항별 예측(val_predictions.jsonl)과 지표(val_metrics.json)로 저장한다.

    문항별 예측은 실패 사례·유형별 분석에, 지표 파일은 A~C 비교표에 쓴다.
    어떤 데이터와 생성 설정으로 나온 점수인지 metadata에 함께 남긴다.
    """
    output_dir, dataset_path = Path(output_dir), Path(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "val_predictions.jsonl"
    with open(predictions_path, "w", encoding="utf-8") as f:
        for row in val_result["predictions"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset_path.name,
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "samples": len(val_result["predictions"]),
        "vision_backbone": config["vision_encoder"]["name"],
        "language_backbone": config["language_model"]["name"],
        "generation": {"max_new_tokens": config["language_model"]["max_new_tokens"], "do_sample": False,
                       "num_beams": 1, "padding_side": "left", "enable_thinking": False},
        "batch_size": batch_size,
        "elapsed_seconds": elapsed_seconds,
        "environment": gpu_environment(device),
    }
    metrics_path = output_dir / "val_metrics.json"
    metrics_path.write_text(json.dumps({"metadata": metadata, "metrics": val_result["metrics"]},
                                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return predictions_path, metrics_path
