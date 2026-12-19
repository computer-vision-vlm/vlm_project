"""이미 준비된 모델의 예측과 평가. 다운로드·가중치 복원은 담당하지 않는다."""

from collections.abc import Callable, Sequence

import torch
from torch.utils.data import SequentialSampler
from tqdm.auto import tqdm

from ..metrics import compute_metrics, score_prediction


class Predictor:
    def __init__(self, model, tokenizer, device, max_new_tokens: int = 16):
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens는 양수여야 합니다.")
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def predict(self, batch: dict[str, torch.Tensor]) -> list[str]:
        """정답 없는 배치를 받아 디코딩한 원본 답변을 반환한다. 평가는 최종 답변만 채점한다."""
        if "labels" in batch:
            raise ValueError("생성용 전처리는 include_answer=False로 설정하세요. 정답이 입력에 들어가면 안 됩니다.")
        inputs = {key: batch[key].to(self.device)
                  for key in ("pixel_values", "input_ids", "attention_mask")}
        # decoder-only 배치 생성은 마지막 위치가 실제 프롬프트 토큰이어야 한다.
        if not torch.all(inputs["attention_mask"][:, -1] == 1):
            raise ValueError("배치 생성에는 padding_side='left'를 사용하세요.")
        context_length = self.model.language_model.model.config.max_position_embeddings
        if inputs["input_ids"].shape[1] + self.max_new_tokens > context_length:
            raise ValueError("입력 길이와 생성 길이가 LLM의 문맥 길이를 초과합니다.")
        self.model.eval()
        # inputs_embeds로 생성하면 반환값에 프롬프트가 포함되지 않고 새로 생성한 토큰만 들어 있다.
        output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return [answer.strip() for answer in self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)]

    def evaluate(self, data_loader, references: Sequence[dict], *, progress: bool = True,
                 on_batch_end: Callable[[list[dict]], None] | None = None) -> dict:
        """순서가 고정된 DataLoader와 같은 순서의 원본 정답을 비교한다."""
        if not isinstance(data_loader.sampler, SequentialSampler) or data_loader.drop_last:
            raise ValueError("평가 DataLoader는 shuffle=False, drop_last=False여야 합니다.")
        if len(data_loader.dataset) != len(references):
            raise ValueError("평가 데이터와 정답 개수가 다릅니다.")
        records = []
        for batch in tqdm(data_loader, desc="Evaluate", disable=not progress):
            predictions = self.predict(batch)
            # 지금까지 채점한 문항 수가 곧 이 배치 첫 문항의 정답 위치다 (순서 고정이 전제).
            start = len(records)
            expected = batch["input_ids"].shape[0]
            if len(predictions) != expected:
                raise ValueError("모델이 반환한 예측 개수가 배치 크기와 다릅니다.")
            batch_records = [score_prediction(references[start + offset], prediction)
                             for offset, prediction in enumerate(predictions)]
            records.extend(batch_records)
            if on_batch_end is not None:
                on_batch_end(batch_records)
        if len(records) != len(references):
            raise ValueError("전체 검증 데이터를 평가하지 못했습니다.")
        return {"metrics": compute_metrics(records), "predictions": records}
