import torch
import torch.nn as nn

class Projector(nn.Module):
  def __init__(self, input_dim: int, output_dim: int):
    super().__init__()
    self.projection = nn.Sequential(
        nn.Linear(input_dim, output_dim),
        nn.GELU(),
        nn.Linear(output_dim, output_dim)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.projection(x)