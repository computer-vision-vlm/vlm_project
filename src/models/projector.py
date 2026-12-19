import torch
import torch.nn as nn

class Projector(nn.Module):
  """
  비전 인코더의 이미지 특징을 LLM 임베딩 공간으로 옮기는 2층 MLP.
  사전학습 가중치 없이 직접 구현했으며, 실험 B와 D에서 학습하는 연결 모듈이다.
  """
  def __init__(self, input_dim: int, output_dim: int):
    # input_dim: 비전 인코더 hidden 크기 (SigLIP2 so400m: 1,152)
    # output_dim: LLM 임베딩 크기 (Qwen3-4B: 2,560)
    super().__init__()
    self.projection = nn.Sequential(
        nn.Linear(input_dim, output_dim),  # 1층: 이미지 특징 차원 -> LLM 임베딩 차원
        nn.GELU(),  # 비선형 활성화 (LLaVA-1.5의 mlp2x_gelu와 같은 구성)
        nn.Linear(output_dim, output_dim)  # 2층: LLM 임베딩 공간 안에서 한 번 더 변환
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, 이미지 토큰 수, input_dim) -> (B, 이미지 토큰 수, output_dim)
    # Linear는 마지막 차원에만 적용되므로 이미지 토큰 수(1,024개)는 그대로 유지된다.
    return self.projection(x)