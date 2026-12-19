import torch

# loss 계산에서 제외할 위치를 표시하는 label 값 (PyTorch cross-entropy의 ignore_index 기본값)
IGNORE_INDEX = -100

class VQAPreprocessor:
  """
  샘플 하나(이미지, 질문, 정답)를 모델 입력으로 바꾼다. 프롬프트 규칙은 이 클래스에만 있다.
  include_answer=True면 학습용(정답과 labels 포함), False면 생성용(질문까지만)이다.
  """
  def __init__(self, tokenizer, image_processor, image_token_id, num_image_tokens, system_prompt="", include_answer=True):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.image_token_id = image_token_id
        self.num_image_tokens = num_image_tokens
        self.system_prompt = system_prompt
        self.include_answer = include_answer

        # id를 문자열 토큰("<|image_pad|>")으로 바꿔 프롬프트에 넣을 수 있게 한다.
        self.image_token = self.tokenizer.convert_ids_to_tokens(self.image_token_id)

  def _build_prompt(self, question: str) -> str:
    """
    주어진 질문을 기반으로 LLM 입력 프롬프트를 생성합니다.
    """
    messages = []

    # system prompt가 설정되어 있다면, 이를 메시지에 추가
    if self.system_prompt:
        messages.append({"role": "system", "content": self.system_prompt})

    # user의 질문을 메시지에 추가, 이미지 토큰을 포함하여 LLM이 이미지와 질문을 함께 처리하도록 유도
    messages.append({"role": "user", "content": f"{self.image_token}\n" + question})

    return self.tokenizer.apply_chat_template(
        messages,
        tokenize=False, # 토크나이징을 하지 않고, 메시지를 그대로 사용
        add_generation_prompt=True, # 생성 프롬프트를 추가하여 모델이 답변을 생성하도록 유도
        enable_thinking=False, # 추론적 사고 모드 비활성화
    )

  def _encode_answer(self, answer: str) -> torch.Tensor:
      """
      정답을 토큰화하고 EOS 토큰을 추가하여 LLM 입력에 적합한 형태로 변환합니다.
      """
      answer_ids = self.tokenizer(answer, add_special_tokens=False).input_ids
      return answer_ids + [self.tokenizer.eos_token_id]

  def _expand_image_tokens(self, input_ids):
      """
      "<|image_pad|>" 토큰을 확장하여 이미지 토큰의 수를 LLM 입력에 적합한 형태로 변환합니다.
      """
      if input_ids.count(self.image_token_id) != 1:
          raise ValueError("입력 시퀀스에는 정확히 하나의 이미지 토큰이 있어야 합니다.")

      position = input_ids.index(self.image_token_id)

      # 자리표시자 1개를 이미지 토큰 수(1,024개)만큼 늘린다.
      # 이 자리들이 VLM._build_embeddings에서 Projector 출력으로 바뀐다.
      return (
          input_ids[:position]
          + [self.image_token_id] * self.num_image_tokens
          + input_ids[position + 1 :]
      )

  def preprocess_text(self, question, answer=None):
      """
      토큰 ID, attention mask, label을 생성하여 LLM 입력에 적합한 형태로 변환합니다.
      """
      # 채팅 템플릿이 특수 토큰을 이미 넣었으므로 add_special_tokens=False로 중복을 막는다.
      prompt = self._build_prompt(question)
      prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids

      prompt_ids = self._expand_image_tokens(prompt_ids)

      input_ids = prompt_ids
      labels = None

      # answer가 제공되면, 정답을 토큰화하고 EOS 토큰을 추가하여 LLM 입력에 적합한 형태로 변환합니다.
      if self.include_answer:
        answer_ids = self._encode_answer(answer)
        input_ids = prompt_ids + answer_ids

        # 프롬프트(이미지 자리 + 질문) 위치는 -100으로 가려 loss에서 제외하고,
        # 정답 토큰과 EOS에서만 loss를 계산한다.
        labels = torch.tensor(
            [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
            dtype=torch.long
        )

      result = {
          "input_ids": torch.tensor(input_ids, dtype=torch.long),
          "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
      }

      if labels is not None:
          result["labels"] = labels

      return result


  def preprocess_image(self, image):
      """
      이미지 데이터를 전처리하여 LLM 입력에 적합한 형태로 변환합니다.
      """
      return self.image_processor(image, return_tensors="pt").pixel_values.squeeze(0)

  def __call__(self, image, question, answer=None):
      """
      이미지, 질문, 정답을 전처리하여 LLM 입력에 적합한 형태로 변환합니다.
      """
      result = self.preprocess_text(question, answer)
      result["pixel_values"] = self.preprocess_image(image)
      return result
