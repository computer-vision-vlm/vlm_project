import argparse
import csv
import gc
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from peft import PeftModel
from torch.utils.data import DataLoader, Subset

"""VLM 실험 A/B/C/D의 검증 NLL 및 생성 기반 VQA Exact Match를 측정한다.

실행 예시: uv run python scripts/evaluate.py --mode all --metric both
평가 결과는 results/ 아래 CSV와 JSON으로 저장하며 학습 가중치는 변경하지 않는다.
"""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import build_model  # noqa: E402
from src.data.preprocess import VQAPreprocessor  # noqa: E402
from src.data.dataset import VQADataset  # noqa: E402
from src.data.collator import VQACollator  # noqa: E402


def load_yaml(path):
    """YAML 설정을 사전으로 읽는다."""
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_answer(text: str) -> str:
    """CLEVR 짧은 답변의 표면 형식을 통일한다 (의미 추론은 하지 않음).

    Thinking 종료 토큰 뒤의 최종 출력만 비교하고, 숫자 단어를 숫자로 바꾼다.
    긴 문장에서 정답을 임의 추출하지 않아 Exact Match를 과대평가하지 않는다.
    """
    text = text.strip()

    # Qwen3의 Thinking 출력 제거
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]

    # 소문자 변환 및 공백 정리
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)

    # 문장 끝의 구두점 제거
    text = re.sub(r"[.!?]+$", "", text)

    # 숫자 표현 통일
    number_map = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
    }

    return number_map.get(text, text)


def make_loader(vlm, training_cfg, max_samples, include_answer):
    """검증용 DataLoader와 원본 정답 레코드를 같은 순서로 구성한다.

    include_answer=True: 정답을 입력에 포함하는 teacher-forced 검증.
    include_answer=False: 정답 없는 프롬프트로 실제 답변 생성.
    """
    tokenizer = vlm.language_model.tokenizer
    preprocessor = VQAPreprocessor(
        tokenizer=tokenizer,
        image_processor=vlm.vision_encoder.processor,
        image_token_id=vlm.image_token_id,
        num_image_tokens=vlm.vision_encoder.num_tokens,
        system_prompt=vlm.language_model.config.system_prompt,
        include_answer=include_answer,
    )
    data_path = ROOT / training_cfg["data"]["val_path"]
    if not data_path.is_file():
        raise FileNotFoundError(f"Validation JSONL not found: {data_path}")

    dataset = VQADataset(data_path, preprocessor)
    count = len(dataset) if max_samples == 0 else min(max_samples, len(dataset))
    # 정답 비교용 원본 레코드를 보관한다. shuffle=False로 loader 순서를 일치시킨다.
    records = dataset.data[:count]
    if count != len(dataset):
        dataset = Subset(dataset, range(count))

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=VQACollator(
            tokenizer=tokenizer,
            max_length=None,
            # 생성 배치에서는 시퀀스의 마지막 위치가 항상 실제 프롬프트 끝이어야 한다.
            padding_side="right" if include_answer else "left",
        ),
    )
    return loader, records


def load_experiment_weights(vlm, mode, training_cfg, device):
    """실험별 Projector와 PEFT LoRA를 로드한다. A는 무학습 초기값 그대로 사용."""
    checkpoint_dir = ROOT / training_cfg["checkpoint"]["dir"]
    b_projector = ROOT / training_cfg["checkpoint"]["baseline_b"]

    if mode != "A":
        projector_path = checkpoint_dir / "D_projector.pt" if mode == "D" else b_projector
        if not projector_path.is_file():
            raise FileNotFoundError(f"Projector checkpoint missing: {projector_path}")
        state = torch.load(projector_path, map_location="cpu", weights_only=True)
        vlm.projector.load_state_dict(state)
        print(f"[{mode}] Projector: {projector_path}", flush=True)

    if mode in ("C", "D"):
        adapter_path = checkpoint_dir / f"{mode}_lora"
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"LoRA adapter missing: {adapter_path}")
        vlm.language_model.model = PeftModel.from_pretrained(
            vlm.language_model.model, str(adapter_path), is_trainable=False
        )
        vlm.language_model.to(device)
        print(f"[{mode}] LoRA: {adapter_path}", flush=True)


def evaluate_teacher_forced(vlm, mode, cfg, device, max_samples):
    """정답 토큰을 포함한 입력에서 토큰별 NLL과 정확도를 계산한다.

    이것은 모델이 답을 스스로 생성했을 때의 VQA Exact Match와 다르다.
    """
    loader, records = make_loader(vlm, cfg, max_samples, include_answer=True)
    nll_sum = 0.0
    correct = 0
    tokens = 0
    with torch.inference_mode():
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            if "labels" not in batch:
                raise ValueError("Teacher-forced evaluation requires labels")
            output = vlm(**batch)
            # 인과적 언어모델은 t번째 logits로 다음(t+1번째) 토큰을 예측한다.
            logits = output.logits[:, :-1, :]
            labels = batch["labels"][:, 1:]
            # 프롬프트와 패딩(label=-100)은 평가에서 제외한다.
            valid = labels != -100
            count = int(valid.sum().item())
            if count:
                nll_sum += float(F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ).item())
                correct += int(((logits.argmax(dim=-1) == labels) & valid).sum().item())
                tokens += count
            print(f"[{mode}/teacher-forced] {step}/{len(records)} tokens={tokens}", flush=True)
    if not tokens:
        raise RuntimeError("No valid answer labels found")
    return {
        "mode": mode,
        "samples": len(records),
        "answer_tokens": tokens,
        "validation_token_nll": round(nll_sum / tokens, 5),
        "teacher_forced_token_accuracy": round(correct / tokens, 5),
    }


def evaluate_generated(vlm, mode, cfg, device, max_samples, max_new_tokens):
    """정답을 주지 않고 답변을 생성한 다음 CLEVR 정답과 Exact Match로 비교한다."""
    loader, records = make_loader(vlm, cfg, max_samples, include_answer=False)
    tokenizer = vlm.language_model.tokenizer
    predictions = []
    exact_count = 0

    with torch.inference_mode():
        for step, (batch, reference) in enumerate(zip(loader, records), start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            # 정답(label)이 모델에 전달되지 않도록 방어적으로 제거한다.
            batch.pop("labels", None)
            generated_ids = vlm.generate(
                pixel_values=batch["pixel_values"],
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=max_new_tokens,
            )
            # 이 프로젝트의 generate는 inputs_embeds를 사용하며 반환값은 새 토큰 ID이다.
            # 원래 생성 문자열은 분석용으로 보존하고, 비교에만 정규화 결과를 사용한다.
            prediction = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
            answer = str(reference.get("answer", ""))
            if not answer:
                raise ValueError(f"Missing reference answer at validation row {step}")
            normalized_prediction = normalize_answer(prediction)
            normalized_answer = normalize_answer(answer)
            is_exact = normalized_prediction == normalized_answer
            exact_count += int(is_exact)
            predictions.append({
                "mode": mode,
                "index": step - 1,
                "image": reference.get("image", ""),
                "question": reference.get("question", ""),
                "answer": answer,
                "prediction": prediction,
                "normalized_answer": normalized_answer,
                "normalized_prediction": normalized_prediction,
                "exact_match": is_exact,
            })
            print(
                f"[{mode}/generate] {step}/{len(records)} "
                f"pred={prediction!r} gold={answer!r} EM={int(is_exact)}",
                flush=True,
            )

    if not predictions:
        raise RuntimeError("No validation examples were evaluated")
    result = {
        "mode": mode,
        "samples": len(predictions),
        "vqa_exact_match_accuracy": round(exact_count / len(predictions), 5),
        "correct_answers": exact_count,
        "max_new_tokens": max_new_tokens,
    }
    return result, predictions


def write_results(output_dir, name, results):
    """실험 요약 및 샘플별 예측을 UTF-8 JSON, Excel 호환 CSV로 저장한다."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{name}.json"
    csv_path = output_dir / f"{name}.csv"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if results:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
    print(f"Saved: {json_path} / {csv_path}", flush=True)


def main():
    """CLI 인자를 해석하고 A~D 실험을 순서대로 평가한다."""
    parser = argparse.ArgumentParser(description="Evaluate VLM checkpoints A/B/C/D")
    parser.add_argument("--mode", choices=["A", "B", "C", "D", "all"], default="all")
    parser.add_argument(
        "--metric", choices=["teacher-forced", "generate", "both"], default="generate",
        help="Use 'generate' for actual VQA Exact Match (default).",
    )
    parser.add_argument("--max-samples", type=int, default=4,
                        help="Validation questions to evaluate (0: all; default: 4)")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.max_samples < 0 or args.max_new_tokens < 1:
        parser.error("--max-samples must be >= 0 and --max-new-tokens must be >= 1")

    model_cfg = load_yaml(ROOT / "configs" / "a_baseline.yaml")
    training_cfg = load_yaml(ROOT / "configs" / "training.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    teacher_results = []
    generation_results = []
    predictions = []
    modes = "ABCD" if args.mode == "all" else args.mode

    for mode in modes:
        print(f"\n=== Evaluating {mode} ({args.metric}) ===", flush=True)
        # A의 랜덤 Projector 초기화와 실험 간 비교 조건을 재현 가능하게 한다.
        torch.manual_seed(training_cfg["experiment"]["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(training_cfg["experiment"]["seed"])

        vlm = build_model(model_cfg, device)
        try:
            load_experiment_weights(vlm, mode, training_cfg, device)
            vlm.eval()
            if args.metric in ("teacher-forced", "both"):
                teacher_results.append(evaluate_teacher_forced(
                    vlm, mode, training_cfg, device, args.max_samples
                ))
            if args.metric in ("generate", "both"):
                result, rows = evaluate_generated(
                    vlm, mode, training_cfg, device, args.max_samples, args.max_new_tokens
                )
                generation_results.append(result)
                predictions.extend(rows)
        finally:
            # 모델을 하나씩 로드/해제해 VRAM 사용량을 줄인다.
            del vlm
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    output_dir = ROOT / "results"
    if teacher_results:
        write_results(output_dir, "evaluation_teacher_forced", teacher_results)
    if generation_results:
        write_results(output_dir, "evaluation_generate", generation_results)
        write_results(output_dir, "evaluation_predictions", predictions)
    for result in teacher_results + generation_results:
        print(result, flush=True)
    if teacher_results:
        print("NOTE: Teacher-forced token accuracy is NOT VQA Exact Match.", flush=True)
    if generation_results:
        print("NOTE: Generation Exact Match is based on simple CLEVR answer normalization.", flush=True)


if __name__ == "__main__":
    main()
