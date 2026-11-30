#!/usr/bin/env python3
"""A/B/C/D VLM 평가·학습 결과를 통합하는 도구 (학습 코드 수정 불필요).

프로젝트 최상위 폴더에서 실행:
  python scripts/aggregate_result.py                  # 기존 Local A/B/C/D 집계
  python scripts/aggregate_result.py --all            # 새 실험까지 자동 탐색·집계
  python scripts/aggregate_result.py --all --output-dir results/my_reports
  python scripts/aggregate_result.py --a outputs/my_a --b outputs/my_b
  python scripts/aggregate_result.py --strict         # 불일치/누락 시 종료 코드 1

--all 자동 탐색 규칙:
  1) outputs/<실험ID>/a, b, c, d/val_metrics.json
  2) outputs/a_baseline_<접미사>, b_alignment_<접미사>, c_lora_<접미사>, d_joint_<접미사>/val_metrics.json
  3) outputs/a_baseline, b_alignment, c_lora, d_joint (기본 그룹)

  예: 기존 *_local과 *_smoke은 각각 독립 그룹으로 탐색한다.
      이름이 없는 A는 모델 및 데이터·평가 설정이 일치하는 그룹에만 재사용한다.

JSON/YAML 설정 및 평가 결과를 읽는다. 모델 가중치(.pt/.safetensors)와
문항별 예측(.jsonl)에는 접근 안함
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# 한 모델 조합 안에서 A→B, B→C/D 관계를 가진 네 학습 단계.
STAGES = ("A", "B", "C", "D")
DEFAULT_DIRS = {
    "A": "outputs/a_baseline_local",
    "B": "outputs/b_alignment_local",
    "C": "outputs/c_lora_local",
    "D": "outputs/d_joint_local",
}
FALLBACK_A = "outputs/a_baseline"
TYPES = ("count", "attribute", "spatial", "ocr")
# CSV의 열 순서를 고정해 다른 팀원의 결과와 비교·병합하기 쉽게 하기
FIELDS = [
    "experiment", "status", "output_dir", "vision_encoder", "language_model",
    "dataset", "dataset_sha256", "eval_samples", "seed", "batch_size", "num_workers",
    "epochs_configured", "epochs_completed", "best_epoch", "best_val_loss",
    "last_train_loss", "last_val_loss", "trainable_parameters", "train_samples",
    "training_elapsed_seconds", "peak_gpu_memory_gb", "evaluation_elapsed_seconds",
    "gpu", "micro_accuracy_pct", "macro_accuracy_pct",
    "count_accuracy_pct", "attribute_accuracy_pct", "spatial_accuracy_pct", "ocr_accuracy_pct",
    "projector_path", "adapter_present", "notes",
]


def dig(obj: Any, *paths: str) -> Any:
    """서로 다른 버전의 기록 JSON에서 후보 키를 차례로 탐색한다."""
    for path in paths:
        node = obj
        for key in path.split("."):
            if not isinstance(node, dict) or key not in node:
                break
            node = node[key]
        else:
            if node is not None:
                return node
    return None


def read_json(path: Path, warnings: list[str], required: bool = False) -> dict:
    """JSON 파일을 읽고, 없는/손상된 파일은 경고 후 빈 dict로 처리한다."""
    if not path.is_file():
        if required:
            warnings.append(f"필수 파일 누락: {path}")
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(obj, dict):
            raise ValueError("JSON 최상위 객체가 dict가 아닙니다")
        return obj
    except (ValueError, OSError) as exc:
        warnings.append(f"JSON 읽기 실패: {path}: {exc}")
        return {}


def read_yaml(path: Path, warnings: list[str]) -> dict:
    """YAML을 안전하게 읽는다. PyYAML이 없어도 평가 JSON 집계는 가능하다."""
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        warnings.append("PyYAML이 없어 config.yaml을 읽지 않았습니다: uv pip install pyyaml")
        return {}
    try:
        obj = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(obj, dict):
            raise ValueError("YAML 최상위 객체가 dict가 아닙니다")
        return obj
    except (ValueError, OSError, yaml.YAMLError) as exc:
        warnings.append(f"YAML 읽기 실패: {path}: {exc}")
        return {}


def accuracy_pct(v: Any) -> float | None:
    """0~1 비율로 기록된 정확도를 백분율 변환"""
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return round(float(v) * 100, 4)
    return None


def get_history(info: dict) -> list[dict]:
    """run_info.json의 학습 이력 저장 위치 차이를 찾기"""
    value = dig(info, "training.history", "trainer.history", "history", "loss_history", "training.epoch_history")
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def collect(stage: str, folder: Path, root: Path, warnings: list[str]) -> tuple[dict, dict]:
    """한 단계의 메타데이터를 CSV 한 행과 상세 JSON 데이터로 변환"""
    metrics = read_json(folder / "val_metrics.json", warnings, required=True)
    info = read_json(folder / "run_info.json", warnings, required=stage != "A")
    config = read_yaml(folder / "config.yaml", warnings)
    # A는 학습을 하지 않으므로 run_info.json/config.yaml이 없어도 정상이다. -> 없어도 작동함
    meta = metrics.get("metadata", {}) if isinstance(metrics.get("metadata"), dict) else {}
    result = metrics.get("metrics", {}) if isinstance(metrics.get("metrics"), dict) else {}
    by_type = result.get("by_type", {}) if isinstance(result.get("by_type"), dict) else {}
    hist = get_history(info)
    last = hist[-1] if hist else {}
    train_data = dig(info, "data.train_samples", "dataset.train_samples", "train_samples", "data.train_size")
    row = {
        "experiment": stage,
        "status": "ok" if result and meta else "missing_metrics",
        "output_dir": str(folder.relative_to(root)) if folder.is_relative_to(root) else str(folder),
        "vision_encoder": dig(meta, "vision_backbone") or dig(config, "vision_encoder.name") or dig(info, "model.vision_encoder"),
        "language_model": dig(meta, "language_backbone") or dig(config, "language_model.name") or dig(info, "model.language_model"),
        "dataset": dig(meta, "dataset"),
        "dataset_sha256": dig(meta, "dataset_sha256"),
        "eval_samples": dig(meta, "samples") or dig(result, "total"),
        "seed": dig(config, "seed") if dig(config, "seed") is not None else dig(info, "config.seed", "seed"),
        "batch_size": dig(meta, "batch_size") or dig(config, "data.batch_size"),
        "num_workers": dig(config, "data.num_workers", "num_workers"),
        "epochs_configured": dig(config, "training.epochs"),
        "epochs_completed": dig(info, "training.epochs_completed", "training.completed_epochs", "epochs_completed") or (len(hist) if hist else None),
        "best_epoch": dig(info, "training.best_epoch", "trainer.best_epoch", "best_epoch"),
        "best_val_loss": dig(info, "training.best_val_loss", "trainer.best_val_loss", "best_val_loss"),
        "last_train_loss": dig(last, "train_loss"),
        "last_val_loss": dig(last, "val_loss"),
        "trainable_parameters": dig(info, "parameters.trainable", "parameter_counts.trainable", "model_parameters.trainable", "trainable_parameters"),
        "train_samples": train_data,
        "training_elapsed_seconds": dig(info, "time.elapsed_seconds", "timing.elapsed_seconds", "time.total_seconds", "training.elapsed_seconds", "elapsed_seconds"),
        "peak_gpu_memory_gb": dig(info, "gpu.peak_memory_gb", "memory.peak_gpu_gb", "time.peak_gpu_memory_gb", "peak_gpu_memory_gb"),
        "evaluation_elapsed_seconds": dig(meta, "elapsed_seconds"),
        "gpu": dig(meta, "environment.gpu_name") or dig(info, "environment.gpu_name"),
        "micro_accuracy_pct": accuracy_pct(dig(result, "micro_accuracy")),
        "macro_accuracy_pct": accuracy_pct(dig(result, "macro_accuracy")),
        "projector_path": dig(config, "projector_path"),
        "adapter_present": (folder / "adapter_model.safetensors").is_file() if stage in ("C", "D") else None,
        "notes": "",
    }
    for typ in TYPES:
        row[f"{typ}_accuracy_pct"] = accuracy_pct(dig(by_type, f"{typ}.accuracy"))
    if stage == "A":
        row["notes"] = "학습하지 않은 Projector; run_info/config.yaml 미생성은 정상"
        row["epochs_completed"] = 0
        row["epochs_configured"] = 0
    elif not info:
        warnings.append(f"{stage}: run_info.json이 없어 학습 이력 필드가 비어 있습니다")
    if stage in ("B", "C", "D") and not config:
        warnings.append(f"{stage}: config.yaml이 없거나 읽지 못하여 설정 필드가 비어 있을 수 있습니다")
    detail = {
        "experiment": stage, "folder": str(folder), "row": row,
        "evaluation_metadata": meta, "evaluation_metrics": result,
        "run_info": info, "saved_config": config,
        "artifact_presence": {name: (folder / name).is_file() for name in (
            "val_metrics.json", "val_predictions.jsonl", "config.yaml", "run_info.json",
            "projector.pt", "adapter_config.json", "adapter_model.safetensors")},
    }
    return row, detail


def compatibility(rows: list[dict]) -> list[str]:
    """한 모델 조합 내에서 데이터와 모델의 불일치를 검사"""
    warns: list[str] = []
    def compare(label: str, key: str) -> None:
        distinct = {str(r[key]) for r in rows if r.get("status") == "ok" and r.get(key) is not None}
        if len(distinct) > 1:
            warns.append(f"비교 조건 불일치 ({label}): {', '.join(sorted(distinct))}")
    for label, key in (("데이터 해시", "dataset_sha256"), ("평가 데이터", "dataset"),
                       ("평가 샘플 수", "eval_samples"), ("Vision Encoder", "vision_encoder"),
                       ("LLM", "language_model")):
        compare(label, key)
    return warns


# 폴더명에 A/B/C/D 단계가 들어 있는 기존 저장 형식을 자동으로 알아낸다.
# 임의의 JSON을 단계로 오인하지 않도록 val_metrics.json의 존재도 확인한다.
FLAT_PATTERN = re.compile(r"^(a_baseline|b_alignment|c_lora|d_joint)(?:_(.+))?$", re.IGNORECASE)
FLAT_STAGE = {"a_baseline": "A", "b_alignment": "B", "c_lora": "C", "d_joint": "D"}
NESTED_STAGE = {
    "a": "A", "b": "B", "c": "C", "d": "D",
    "a_baseline": "A", "b_alignment": "B", "c_lora": "C", "d_joint": "D",
}


def safe_group_name(value: str) -> str:
    """실험 ID를 기록"""
    name = re.sub(r"[^a-zA-Z0-9가-힣._-]+", "_", value).strip("._-")
    return name or "unnamed"


def quick_identity(folder: Path) -> tuple[Any, Any, Any, Any]:
    """A 자동 연결을 위해 모델과 데이터/평가 조건을 읽기"""
    try:
        doc = json.loads((folder / "val_metrics.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return (None, None, None, None)
    meta = doc.get("metadata") or {}
    metrics = doc.get("metrics") or {}
    if not isinstance(meta, dict) or not isinstance(metrics, dict):
        return (None, None, None, None)
    generation = meta.get("generation")
    eval_signature = (generation, metrics.get("normalization"),
                      metrics.get("postprocessing"), metrics.get("reference_policy"))
    return (meta.get("vision_backbone"), meta.get("language_backbone"),
            (meta.get("dataset_sha256"), meta.get("samples")), eval_signature)


def discover_groups(outputs: Path, warnings: list[str]) -> dict[str, dict[str, Path]]:
    """outputs 하위의 여러 실험을 자동 분류한다.

    두 가지 레이아웃을 지원한다:
      - 기존 평면형: outputs/b_alignment_local/ 등
      - 권장 계층형: outputs/clip_qwen17b/b/ 등
    폴더 이름을 실험 그룹으로 삼되, 같은 그룹 안의 모델 일치 여부는
    후속 compatibility()에서도 확인한다.
    """
    groups: dict[str, dict[str, Path]] = {}
    if not outputs.is_dir():
        warnings.append(f"자동 탐색 경로가 없습니다: {outputs}")
        return groups

    for entry in sorted(outputs.iterdir()):
        if not entry.is_dir():
            continue
        flat = FLAT_PATTERN.fullmatch(entry.name)
        if flat:
            stage = FLAT_STAGE[flat.group(1).lower()]
            group = flat.group(2) or "default"
            if (entry / "val_metrics.json").is_file():
                groups.setdefault(group, {})[stage] = entry
            else:
                warnings.append(f"평가 파일이 없어 자동 집계에서 제외: {entry}")
            continue

        # 하나의 모델 조합 아래 A/B/C/D 폴더를 두는 형식.
        found = False
        for sub in sorted(entry.iterdir()):
            if not sub.is_dir():
                continue
            stage = NESTED_STAGE.get(sub.name.lower())
            if stage is None:
                continue
            if (sub / "val_metrics.json").is_file():
                groups.setdefault(entry.name, {})[stage] = sub
                found = True
            else:
                warnings.append(f"평가 파일이 없어 자동 집계에서 제외: {sub}")
        if found and entry.name.lower() in ("results", "experiments"):
            warnings.append(f"실험 ID 확인 권장: {entry}")

    # 지금 사용자가 만든 파일은 A가 outputs/a_baseline에만 있고 B/C/D는 *_local에 있는 구조, 동일 조건이 확인될 때만 A를 local에 연결한다.
    default_a = groups.get("default", {}).get("A")
    copied_default_a = False
    if default_a is not None:
        a_id = quick_identity(default_a)
        for group_name, paths in groups.items():
            if group_name == "default" or "A" in paths or not paths:
                continue
            known = [quick_identity(path) for path in paths.values()]
            # 네 항목이 모두 존재하고 동일할 때만 자동 연결
            if all(None not in sig[:3] and sig == a_id for sig in [a_id, *known]):
                paths["A"] = default_a
                copied_default_a = True
                warnings.append(f"{group_name}: 공통 A 결과 {default_a}를 같은 모델/평가 조건으로 확인해 연결했습니다")
    # A만 들어 있는 default 그룹이 Local 그룹에 연결됐다면 중복 집계를 피한다.
    if copied_default_a and set(groups.get("default", {})) == {"A"}:
        groups.pop("default")
    return groups


def compare_evaluation(details: list[dict]) -> list[str]:
    """평가 방식(생성 옵션·정규화·후처리·정답 정책)의 차이를 경고한다."""
    warnings: list[str] = []
    reference: dict[str, Any] | None = None
    for detail in details:
        m, v = detail["evaluation_metadata"], detail["evaluation_metrics"]
        if not m or not v:
            continue
        signature = {"generation": m.get("generation"),
                     "normalization": v.get("normalization"),
                     "postprocessing": v.get("postprocessing"),
                     "reference_policy": v.get("reference_policy")}
        if reference is None:
            reference = signature
        else:
            for key, value in signature.items():
                if value != reference[key]:
                    warnings.append(f"평가 설정 불일치: {detail['experiment']}의 {key}")
    return warnings


def summarize_one_group(group: str, paths: dict[str, Path], root: Path,
                        *, warn_missing_stages: bool) -> dict:
    """지정된 한 모델 조합의 A~D를 읽고 비교 경고를 구성한다."""
    warnings: list[str] = []
    rows, details = [], []
    for stage in STAGES:
        folder = paths.get(stage)
        if folder is None:
            if warn_missing_stages:
                warnings.append(f"{group}: {stage} 결과 없음 (부분 실험은 정상일 수 있습니다)")
            continue
        row, detail = collect(stage, folder, root, warnings)
        row["group"] = group
        details.append(detail)
        rows.append(row)
    warnings.extend(compatibility(rows))
    warnings.extend(compare_evaluation(details))
    return {"group": group, "warnings": list(dict.fromkeys(warnings)),
            "comparison": rows, "details": details}


def write_report(report: dict, out: Path) -> tuple[Path, Path]:
    """CSV는 Excel 호환 UTF-8 BOM, JSON은 한글을 보존 후 저장한다."""
    out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out / "summary.csv", out / "summary.json"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["comparison"])
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    return csv_path, json_path


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B/C/D VLM 결과를 모델 조합별 CSV/JSON으로 집계")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="프로젝트 루트 (기본: 현재 폴더)")
    parser.add_argument("--a", type=Path, default=None, help="A 결과 폴더 (수동 집계)")
    parser.add_argument("--b", type=Path, default=None, help="B 결과 폴더 (수동 집계)")
    parser.add_argument("--c", type=Path, default=None, help="C 결과 폴더 (수동 집계)")
    parser.add_argument("--d", type=Path, default=None, help="D 결과 폴더 (수동 집계)")
    parser.add_argument("--all", action="store_true", help="outputs/의 모든 모델 조합 자동 탐색 및 통합")
    parser.add_argument("--output-dir", type=Path, default=None, help="결과 저장 폴더 (기본: 기존 결과 폴더 또는 --all 시 results/experiments)")
    parser.add_argument("--strict", action="store_true", help="모든 경고에 대해 종료 코드 1")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.all and any(getattr(args, stage.lower()) is not None for stage in STAGES):
        parser.error("--all은 --a/--b/--c/--d 수동 지정과 함께 사용할 수 없습니다")

    if args.all:
        # 이미 저장된 완료 평가 결과만 조사한다. 학습과 모델 로딩은 하지 않는다.
        discovery_warnings: list[str] = []
        groups = discover_groups(root / "outputs", discovery_warnings)
        if not groups:
            print("자동 탐색된 평가 결과가 없습니다.", file=sys.stderr)
            for warning in discovery_warnings:
                print(f"WARNING: {warning}", file=sys.stderr)
            return 1

        base_dir = args.output_dir or Path("results/experiments")
        base_dir = base_dir if base_dir.is_absolute() else root / base_dir
        all_rows: list[dict] = []
        reports: dict[str, dict] = {}
        for name, paths in sorted(groups.items()):
            report = summarize_one_group(name, paths, root, warn_missing_stages=True)
            report.update({"generated_at": datetime.now(timezone.utc).isoformat(),
                           "project_root": str(root)})
            reports[name] = report
            out = base_dir / safe_group_name(name)
            csv_path, json_path = write_report(report, out)
            print(f"[{name}] {', '.join(sorted(paths))} → {csv_path} / {json_path}")
            all_rows.extend(report["comparison"])

        # 전체 비교용 CSV에는 group 열을 추가해 같은 A/B/C/D를 구분
        base_dir.mkdir(parents=True, exist_ok=True)
        overall_csv = base_dir / "all_experiments.csv"
        with overall_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["group", *FIELDS], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        overall_json = base_dir / "all_experiments.json"
        overall_json.write_text(json.dumps({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "project_root": str(root), "discovery_warnings": discovery_warnings,
            "groups": reports, "comparison": all_rows,
        }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"전체 통합: {overall_csv} / {overall_json}")
        all_warnings = discovery_warnings[:]
        for name, report in reports.items():
            for warn in report["warnings"]:
                all_warnings.append(f"[{name}] {warn}")
        for warning in dict.fromkeys(all_warnings):
            print(f"WARNING: {warning}", file=sys.stderr)
        return 1 if args.strict and all_warnings else 0

    # --all 없이 실행하는 기존 방식도 이전과 동일하게 유지
    folders: dict[str, Path] = {}
    for stage in STAGES:
        supplied = getattr(args, stage.lower())
        relative = supplied if supplied is not None else Path(DEFAULT_DIRS[stage])
        folder = relative if relative.is_absolute() else root / relative
        if stage == "A" and supplied is None and not folder.is_dir() and (root / FALLBACK_A).is_dir():
            folder = root / FALLBACK_A
            print(f"WARNING: A는 {FALLBACK_A} 폴더를 사용합니다", file=sys.stderr)
        folders[stage] = folder
    report = summarize_one_group("manual", folders, root, warn_missing_stages=False)
    report.update({"generated_at": datetime.now(timezone.utc).isoformat(),
                   "project_root": str(root)})
    out = args.output_dir or Path("results/experiments/siglip2_base224_qwen3_17b")
    out = out if out.is_absolute() else root / out
    csv_path, json_path = write_report(report, out)
    print(f"Saved: {csv_path}\nSaved: {json_path}")
    for row in report["comparison"]:
        print(f"  {row['experiment']}: {row['status']} | Micro={row['micro_accuracy_pct']}% | Macro={row['macro_accuracy_pct']}%")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}", file=sys.stderr)
    return 1 if args.strict and report["warnings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
