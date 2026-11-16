from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.models.vision_encoder import VisionEncoder, VisionEncoderConfig
from src.models.language_model import LanguageModel, LanguageModelConfig
from src.models.projector import Projector
from src.models.vlm import VLM

from src.data.preprocess import VQAPreprocessor
from src.data.dataset import VQADataset
from src.data.collator import VQACollator

from scripts.train import train_model


# 프로젝트 루트: 설정 파일과 학습 데이터 경로를 현재 파일 위치에 맞춰 해석한다.
ROOT = Path(__file__).resolve().parent


# 모델/학습 YAML 설정을 딕셔너리로 읽는다.
def load_config(path):
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


# 고정된 비전 인코더와 LLM, 학습 대상 Projector를 연결해 VLM을 구성한다.
# 평가 스크립트에서도 동일한 모델 초기화를 재사용한다.
def build_model(config, device):
    # SigLIP2가 이미지 패치 특징을 추출한다.
    vision = VisionEncoder(
        VisionEncoderConfig(**config["vision_encoder"])
    )

    # Qwen3가 결합된 이미지/질문 임베딩에서 정답 토큰을 예측한다.
    language = LanguageModel(
        LanguageModelConfig(**config["language_model"])
    )

    # 비전 특징 차원을 LLM 임베딩 차원에 맞추는 2층 MLP.
    projector = Projector(
        vision.hidden_size,
        language.hidden_size
    )

    # 질문 프롬프트 안의 이미지 자리표시자 토큰 ID를 확인한다.
    image_token_id = language.tokenizer.convert_tokens_to_ids(
        language.IMAGE_PLACEHOLDER
    )

    # VLM은 이미지 특징을 Projector로 변환해 텍스트 임베딩의 이미지 자리에 삽입한다.
    vlm = VLM(
        vision_encoder=vision,
        projector=projector,
        language_model=language,
        image_token_id=image_token_id
    )

    # 모델 전체를 선택된 장치(CUDA 또는 CPU)로 이동한다.
    return vlm.to(device)


# JSONL의 이미지/질문/정답을 학습용 텐서 배치로 변환한다.
def build_train_loader(vlm, config):
    tokenizer = vlm.language_model.tokenizer

    # 학습 모드에서는 정답 토큰을 포함하고 프롬프트 토큰의 loss는 마스킹한다.
    preprocessor = VQAPreprocessor(
        tokenizer=tokenizer,
        image_processor=vlm.vision_encoder.processor,
        image_token_id=vlm.image_token_id,
        num_image_tokens=vlm.vision_encoder.num_tokens,
        system_prompt=vlm.language_model.config.system_prompt,
        include_answer=True,
    )

    dataset = VQADataset(
        ROOT / config["data"]["train_path"],
        preprocessor
    )

    # 배치 내 시퀀스 길이를 맞추고 이미지를 하나의 텐서로 묶는다.
    collator = VQACollator(
        tokenizer=tokenizer,
        max_length=None,
        padding_side="right",
    )

    # shuffle=True로 매 Epoch마다 학습 샘플 순서를 섞는다.
    return DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=True,
        num_workers=config["data"]["num_workers"],
        collate_fn=collator,
    )


# training.yaml의 실험 모드에 따라 체크포인트/LoRA를 준비한 후 학습을 시작한다.
def main():
    model_config = load_config(
        ROOT / "configs/a_baseline.yaml"
    )

    training_config = load_config(
        ROOT / "configs/training.yaml"
    )

    # Projector 초기화와 데이터 셔플 등의 재현성을 위한 난수 시드.
    seed = training_config["experiment"]["seed"]
    torch.manual_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    vlm = build_model(model_config, device)

    mode = training_config["experiment"]["mode"]

    # C/D는 B에서 학습한 Projector로 시작한다.
    # C는 Projector를 고정하고 LoRA만, D는 둘 다 학습한다(train.py에서 설정).
    if mode in ("C", "D"):
        # B 실험에서 학습된 Projector 로드
        checkpoint_path = (
            ROOT / training_config["checkpoint"]["baseline_b"]
        )

        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        vlm.projector.load_state_dict(state)
        print("Loaded B Projector:", checkpoint_path)

        # Qwen3에 LoRA 추가
        from src.models.lora import attach_lora

        attach_lora(
            vlm.language_model,
            training_config
        )

        # 새로 추가된 LoRA도 GPU에 배치
        vlm.to(device)

    
    # 설정된 학습 데이터셋을 불러오고 실험별 학습 루프에 넘긴다.
    train_loader = build_train_loader(
        vlm, training_config
    )

    train_model(
        vlm,
        train_loader,
        device,
        training_config
    )


if __name__ == "__main__":
    main()
