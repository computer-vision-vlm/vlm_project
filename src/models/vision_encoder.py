from dataclasses import dataclass

from transformers import SiglipVisionModel, AutoImageProcessor
import torch
import torch.nn as nn

@dataclass
class VisionEncoderConfig:
  name: str = (""
               "") # 모델 이름
  dtype: str = "bfloat16" # 데이터 타입

class VisionEncoder(nn.Module):
  """
  고정(frozen)된 SigLIP2 비전 인코더. 이미지를 패치 단위 특징 벡터로 바꾼다.
  모든 실험(A~D)에서 학습하지 않는다.
  """
  def __init__(self, config: VisionEncoderConfig):
    super().__init__()
    self.config = config
    self.model = SiglipVisionModel.from_pretrained(config.name, dtype=getattr(torch, config.dtype))
    self.processor = AutoImageProcessor.from_pretrained(config.name)

    self.model.requires_grad_(False)  # 모델의 모든 파라미터를 고정 (학습되지 않도록 설정)
    self.train(mode=False)  # 모델을 평가 모드로 설정 (dropout, batchnorm 등 비활성화)

    self.hidden_size = self.model.config.hidden_size
    # 토큰 수 계산: (이미지 한 변 / 패치 크기)^2 = (512 / 16)^2 = 1,024
    self.num_tokens = (self.model.config.image_size // self.model.config.patch_size) ** 2

  def train(self, mode: bool = True):
    """모델을 학습 모드로 전환할 때, SigLIP 모델은 항상 평가 모드로 유지"""
    super().train(mode)
    self.model.eval()  # SigLIP 모델은 항상 평가 모드로 유지
    return self

  # 인코더는 학습하지 않으므로 기울기를 계산하지 않아 메모리와 시간을 줄인다.
  @torch.no_grad()
  def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
    # 전처리 후 픽셀 값 변환
    pixel_values = pixel_values.to(
        device=self.model.device,
        dtype=self.model.dtype
    )
    # SigLIP 모델을 통해 이미지 임베딩 추출
    outputs = self.model(
        pixel_values=pixel_values,
        output_hidden_states=True,
        return_dict=True
    )

    # (batch_size, num_tokens, hidden_size)
    # SigLIP 모델의 마지막 두 번째 hidden state를 반환 -> 텍스트와의 정렬 및 국소적 특징 보존에 더 유리
    return outputs.hidden_states[-2]