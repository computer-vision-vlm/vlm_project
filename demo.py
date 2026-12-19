"""발표 시연용 추론 스크립트: questions.csv의 이미지·질문을 최종 모델에 넣어 results.csv를 만든다.

    python demo.py                 # 인자 없이 실행하면 4팀 경로(~/CVProject/Test/results/4/results.csv)에 저장
    python demo.py --weights outputs/e_lora_all --questions ~/CVProject/Test/questions.csv \
        --images ~/CVProject/Test/img --output ~/CVProject/Test/results/4/results.csv

가중치 폴더에는 노트북이 저장한 projector.pt(학습 설정 포함)와 LoRA adapter가 있어야 한다.
E처럼 base_adapter/가 있으면 원본 LLM에 base_adapter(D+ LoRA)를 먼저 병합한 뒤 adapter를 적용한다.
생성은 평가와 같은 greedy·왼쪽 패딩이고, 후처리는 평가와 같은 extract_final_answer만 쓴다.
"""
import argparse
import csv
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from peft import PeftModel
from PIL import Image

from src.data.collator import VQACollator
from src.data.postprocess import extract_final_answer
from src.data.preprocess import VQAPreprocessor
from src.engine.predictor import Predictor
from src.models.language_model import LanguageModel, LanguageModelConfig
from src.models.projector import Projector
from src.models.vision_encoder import VisionEncoder, VisionEncoderConfig
from src.models.vlm import VLM

TEST_ROOT = Path("~/CVProject/Test").expanduser()
DEFAULT_TEAM = 4  # 우리 팀 번호. 인자 없이 실행하면 이 팀의 결과 폴더에 저장한다
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def has_adapter(path: Path) -> bool:
    return all((path / name).is_file() for name in ADAPTER_FILES)


def load_model(weights: Path, device: torch.device):
    """projector.pt에 저장된 학습 설정으로 모델을 조립하고 학습한 가중치만 덮어쓴다."""
    checkpoint_path = weights / "projector.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"{checkpoint_path}가 없습니다. 예: uv run hf download songbeom/vlm-e-lora-all --local-dir {weights}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]

    vision_encoder = VisionEncoder(VisionEncoderConfig(**config["vision_encoder"]))
    language_model = LanguageModel(LanguageModelConfig(**config["language_model"]))
    projector = Projector(input_dim=vision_encoder.hidden_size, output_dim=language_model.hidden_size)
    projector.load_state_dict(checkpoint["projector_state_dict"], strict=True)

    base_adapter = checkpoint.get("base_adapter")
    if base_adapter:  # E: 원본 LLM + D+ LoRA(병합) + E LoRA
        if not has_adapter(weights / base_adapter):
            raise FileNotFoundError(f"{weights / base_adapter}에 base adapter 파일이 없습니다.")
        language_model.model = PeftModel.from_pretrained(language_model.model, weights / base_adapter).merge_and_unload()
    if has_adapter(weights):
        language_model.model = PeftModel.from_pretrained(language_model.model, weights)
    elif config.get("lora"):
        raise FileNotFoundError(f"설정에 LoRA가 있는데 {weights}에 adapter 파일이 없습니다.")

    tokenizer = language_model.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    vlm = VLM(vision_encoder=vision_encoder, projector=projector, language_model=language_model,
              image_token_id=tokenizer.convert_tokens_to_ids(language_model.IMAGE_PLACEHOLDER))
    vlm.requires_grad_(False)
    return vlm.to(device).eval(), config


def read_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:  # 엑셀이 붙이는 BOM 허용
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"filename", "prompt"} <= {name.strip() for name in reader.fieldnames}:
            raise ValueError(f"{path}의 첫 줄은 filename,prompt여야 합니다. 현재: {reader.fieldnames}")
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        return [{"filename": row["filename"] or "", "prompt": row["prompt"] or ""} for row in reader]


def find_image(image_dir: Path, filename: str) -> Path | None:
    """파일명을 그대로 찾고, 없으면 대소문자만 다른 파일을 찾는다."""
    if not filename.strip():
        return None
    path = image_dir / filename.strip()
    if path.is_file():
        return path
    lowered = filename.strip().lower()
    matches = [p for p in image_dir.iterdir() if p.name.lower() == lowered and p.is_file()]
    return matches[0] if len(matches) == 1 else None


def partial_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return NamedTemporaryFile(mode="w", dir=path.parent, prefix=f"{path.stem}.",
                              suffix=f".partial{path.suffix}", encoding="utf-8", newline="", delete=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--team", type=int, default=DEFAULT_TEAM,
                    help=f"팀 번호 (기본 {DEFAULT_TEAM}). --output이 없으면 ~/CVProject/Test/results/<팀 번호>/results.csv에 저장")
    ap.add_argument("--weights", type=Path, default=Path("outputs/e_lora_all"), help="최종 모델 가중치 폴더")
    ap.add_argument("--questions", type=Path, default=TEST_ROOT / "questions.csv")
    ap.add_argument("--images", type=Path, default=TEST_ROOT / "img")
    ap.add_argument("--output", type=Path, help="결과 CSV 경로")
    ap.add_argument("--raw-output", type=Path, default=Path("outputs/demo/results_raw.jsonl"),
                    help="후처리 전 원본 답변과 시간 기록")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", help="cuda, mps, cpu (기본: 자동)")
    args = ap.parse_args()

    if args.output is None:
        args.output = TEST_ROOT / "results" / str(args.team) / "results.csv"

    if args.batch_size < 1:
        ap.error("--batch-size는 1 이상이어야 합니다.")
    if not args.images.is_dir():
        ap.error(f"이미지 폴더를 찾을 수 없습니다: {args.images}")

    # 모델을 올리기 전에 입력부터 확인한다 (모델 로드에 1~2분 걸림)
    questions = read_questions(args.questions)
    if not questions:
        raise ValueError(f"{args.questions}에 질문이 없습니다.")
    for row in questions:
        row["path"] = find_image(args.images, row["filename"])
    missing = [row["filename"] for row in questions if row["path"] is None]
    print(f"질문 {len(questions)}개, 이미지 폴더 {args.images}")
    if len(missing) == len(questions):
        raise SystemExit(f"처리할 이미지가 없습니다. 누락된 파일명: {missing}")
    if missing:
        print(f"[경고] 누락된 이미지 {len(missing)}개: {missing}")

    torch.manual_seed(0)
    device = pick_device(args.device)
    started = time.time()
    vlm, config = load_model(args.weights, device)
    tokenizer = vlm.language_model.tokenizer
    print(f"모델 로드 {time.time() - started:.0f}초 ({device}, {config['language_model']['name']}, "
          f"{config['vision_encoder']['name']}, 가중치 {args.weights})")

    preprocessor = VQAPreprocessor(
        tokenizer=tokenizer, image_processor=vlm.vision_encoder.processor, image_token_id=vlm.image_token_id,
        num_image_tokens=vlm.vision_encoder.num_tokens,
        system_prompt=config["language_model"]["system_prompt"], include_answer=False)
    collator = VQACollator(tokenizer, vlm.language_model.model.config.max_position_embeddings, padding_side="left")
    predictor = Predictor(model=vlm, tokenizer=tokenizer, device=device,
                          max_new_tokens=config["language_model"]["max_new_tokens"])

    failures = []
    with partial_output(args.output) as out, partial_output(args.raw_output) as raw_out:
        writer = csv.writer(out)
        writer.writerow(["filename", "prompt", "answer"])

        for start in range(0, len(questions), args.batch_size):
            rows = questions[start:start + args.batch_size]
            samples, ready = [], []
            for row in rows:
                if row["path"] is None:
                    row["error"] = "이미지 파일 누락"
                    continue
                if not row["prompt"].strip():
                    row["error"] = "질문 누락"
                    continue
                try:
                    with Image.open(row["path"]) as image:
                        rgb = image.convert("RGB")
                except (OSError, Image.DecompressionBombError) as error:
                    row["error"] = f"이미지 읽기 실패 ({error})"
                    continue
                samples.append(preprocessor(image=rgb, question=row["prompt"]))
                ready.append(row)
            tick = time.time()
            raw_answers = predictor.predict(collator(samples)) if samples else []
            seconds = (time.time() - tick) / max(len(samples), 1)
            for row, raw in zip(ready, raw_answers, strict=True):
                row["raw_answer"] = raw

            for offset, row in enumerate(rows, start=start + 1):
                raw = row.get("raw_answer", "")
                answer = " ".join(extract_final_answer(raw).split())  # CSV 한 칸에 들어가도록 줄바꿈·연속 공백을 공백 하나로
                if not answer:
                    reason = row.get("error", "모델의 최종 답변이 비어 있습니다")
                    failures.append(f"{offset}번 {row['filename'] or '(파일명 없음)'}: {reason}")
                writer.writerow([row["filename"], row["prompt"], answer])
                raw_out.write(json.dumps({"filename": row["filename"], "prompt": row["prompt"], "raw_answer": raw,
                                          "answer": answer, "seconds": round(seconds, 2)}, ensure_ascii=False) + "\n")
                print(f"[{offset:>2}/{len(questions)}] {row['filename']} | {row['prompt']} → {answer}")
            out.flush()
            raw_out.flush()

    if failures:
        raise SystemExit(f"{len(failures)}개 문항 실패. 부분 CSV: {out.name}\n"
                         f"원본 응답: {raw_out.name}\n" + "\n".join(failures))

    Path(raw_out.name).replace(args.raw_output)
    Path(out.name).replace(args.output)
    print(f"저장: {args.output} ({len(questions)}행, 전체 {time.time() - started:.0f}초)")


if __name__ == "__main__":
    main()
