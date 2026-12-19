import torch
import torch.nn as nn

from .vision_encoder import VisionEncoder
from .projector import Projector
from .language_model import LanguageModel

class VLM(nn.Module):
    """
    Vision Encoder(고정) -> Projector(학습) -> LLM(고정, 필요 시 LoRA)을 하나로 묶은 모델.
    학습(forward)과 생성(generate)이 같은 _build_embeddings를 거치므로 입력 구성이 항상 같다.
    """
    def __init__(
        self,
        vision_encoder: VisionEncoder,
        projector: Projector,
        language_model: LanguageModel,
        image_token_id: int,
    ):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.projector = projector
        self.language_model = language_model
        # 프롬프트에서 이미지가 들어갈 자리를 표시하는 토큰 id (<|image_pad|>).
        # 전처리(VQAPreprocessor)와 같은 값을 써야 자리를 정확히 찾을 수 있다.
        self.image_token_id = image_token_id

    def _build_embeddings(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        이미지와 텍스트를 LLM 입력 임베딩으로 변환합니다.
        1. 이미지 -> SigLIP -> Projector -> LLM 임베딩
        2. 텍스트 -> LLM 임베딩
        3. 이미지와 텍스트 임베딩을 연결하여 최종 입력 임베딩 생성
        """
        llm = self.language_model
        embedding_weight = llm.model.get_input_embeddings().weight

        # 1. 이미지 특징 추출
        # (B, C, H, W) -> (B, num_tokens, D)
        image_features = self.vision_encoder(pixel_values)
        # 인코더는 bf16, Projector는 fp32이므로 경계에서 dtype·device를 Projector에 맞춘다.
        projector_weight = next(self.projector.parameters())
        image_features = image_features.to(
            device=projector_weight.device,
            dtype=projector_weight.dtype
        )

        # 2. LLM의 입력 임베딩 차원으로 변환
        # (B, num_tokens, D) -> (B, num_tokens, LLM_hidden_size)
        # Projector 출력(fp32)은 다시 LLM 임베딩의 dtype(bf16)·device로 바꾼다.
        image_embeds = self.projector(image_features).to(
            device=embedding_weight.device,
            dtype=embedding_weight.dtype
        )

        if input_ids.shape[0] != image_embeds.shape[0]:
            raise ValueError("이미지와 텍스트의 배치 크기가 다릅니다.")

        # 3. 텍스트 임베딩 생성
        text_embeds = llm.embed(input_ids)
        # 이미지 자리(True)와 일반 텍스트 자리(False)를 구분하는 마스크: (B, 시퀀스 길이)
        image_token_mask = (input_ids == self.image_token_id)

        # masked_scatter는 자리 수가 모자라도 오류 없이 일부만 채우므로,
        # 샘플마다 이미지 자리 수가 이미지 토큰 수와 같은지 먼저 확인한다.
        image_token_counts = image_token_mask.sum(dim=1)
        if not torch.all(image_token_counts == image_embeds.shape[1]):
            raise ValueError(
                "각 샘플의 이미지 자리 수가 실제 이미지 특징 토큰 수와 다릅니다."
        )


        # 4. 이미지 자리의 임베딩을 실제 이미지 임베딩으로 대체
        # 마스크가 True인 위치에 image_embeds 값을 앞에서부터 순서대로 채운다.
        # 텍스트 자리의 임베딩은 그대로 남는다.
        inputs_embeds = text_embeds.masked_scatter(
            image_token_mask.unsqueeze(-1),
            image_embeds.reshape(-1),
        )

        return inputs_embeds

    @torch.inference_mode()
    def generate(self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """추론: 이미지+질문 임베딩을 넣고 답변 토큰을 생성한다 (정답은 입력에 없다)."""
        input_embeds = self._build_embeddings(pixel_values, input_ids)

        return self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            max_new_tokens=kwargs.pop("max_new_tokens", self.language_model.config.max_new_tokens),
            **kwargs,
        )


    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ):
        """학습·검증: labels가 -100이 아닌 정답 토큰에 대해서만 LLM이 cross-entropy loss를 계산한다."""
        inputs_embeds = self._build_embeddings(pixel_values, input_ids)
        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels
        )