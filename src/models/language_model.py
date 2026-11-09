from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

@dataclass
class LanguageModelConfig:
  """
  llm 기본 설정을 위한 데이터 클래스
  """
  name: str = "Qwen/Qwen3-1.7B" # 모델 이름
  dtype: str = "bfloat16" # 데이터 타입
  max_new_tokens: int = 16 # 최대 생성 토큰 수
  system_prompt: str = "" # 시스템 프롬프트 (모델에게 특정 역할을 부여하거나 지침을 제공하는 데 사용)

class LanguageModel(nn.Module):
  IMAGE_PLACEHOLDER = "<|image_pad|>"

  def __init__(self, config: LanguageModelConfig):
    super().__init__()
    self.config = config
    self.model = AutoModelForCausalLM.from_pretrained(
        config.name,
        dtype=getattr(torch, config.dtype)
    )
    self.tokenizer = AutoTokenizer.from_pretrained(config.name)
    self.hidden_size = self.model.config.hidden_size

    self.model.requires_grad_(False) # 모델의 모든 파라미터를 고정 (학습되지 않도록 설정)

  def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
    """
    주어진 input_ids를 임베딩 벡터로 변환합니다.
    """
    return self.model.get_input_embeddings()(input_ids)


  def forward(self, inputs_embeds: torch.Tensor, attention_mask, labels=None) -> dict:
    return self.model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        return_dict=True
    )

  @torch.inference_mode()
  def generate(self, inputs_embeds, attention_mask, **kwargs) -> torch.Tensor:
      # greedy decoding으로 답변 생성
      return self.model.generate(
          inputs_embeds=inputs_embeds,
          attention_mask=attention_mask,
          max_new_tokens=kwargs.pop("max_new_tokens", self.config.max_new_tokens),
          do_sample=False,
          num_beams=1,
          pad_token_id=self.tokenizer.pad_token_id,
          **kwargs,
      )





