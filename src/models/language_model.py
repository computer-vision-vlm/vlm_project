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
  """
  텍스트 전용 LLM(Qwen3)을 감싼 모듈. 임베딩 조회, forward(loss 계산), greedy 생성만 담당한다.
  원본 가중치는 고정하고, 실험 C·D에서는 노트북에서 self.model에 LoRA adapter를 붙인다.
  """
  # Qwen 토크나이저에 이미 있는 미사용 특수 토큰을 이미지 자리표시자로 빌려 쓴다.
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
    # 이미지 임베딩이 섞여 있으므로 input_ids가 아니라 inputs_embeds를 직접 넣는다.
    # labels를 주면 다음 토큰 예측 cross-entropy loss가 outputs.loss로 반환된다.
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
          do_sample=False,  # 샘플링 없이 확률이 가장 높은 토큰만 선택 (결과 재현 가능)
          num_beams=1,  # beam search 미사용
          pad_token_id=self.tokenizer.pad_token_id,
          **kwargs,
      )





