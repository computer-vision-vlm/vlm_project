import torch
from torch.nn.utils.rnn import pad_sequence
from .preprocess import IGNORE_INDEX

class VQACollator:
    """
    길이가 다른 샘플들을 하나의 배치 텐서로 묶는다.
    padding_side는 학습에서는 "right", 생성에서는 "left"를 쓴다.
    (생성은 마지막 위치 다음 토큰을 예측하므로 패딩이 오른쪽에 있으면 안 된다.)
    """
    def __init__(self, tokenizer, max_length, padding_side="right"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding_side = padding_side


    def _pad_text(self, samples):
        """
        주어진 샘플들의 "input_ids"와 "attention_mask"를 패딩하여 동일한 길이로 맞춥니다.
        """
        features = [{
            "input_ids": sample["input_ids"].tolist(),
            "attention_mask": sample["attention_mask"].tolist(),
        } for sample in samples]

        return dict(
            self.tokenizer.pad(
                features,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
                padding_side=self.padding_side
            )

        )

    def _pad_labels(self, samples):
        """
        주어진 샘플들의 "labels"를 패딩하여 동일한 길이로 맞춥니다.
        """
        return pad_sequence(
            [sample["labels"] for sample in samples],
            batch_first=True,
            # 패딩 위치도 -100으로 채워 loss에서 제외한다.
            padding_value=IGNORE_INDEX,
            padding_side=self.padding_side,
        )

    def __call__(self, batch):
        """
        주어진 배치의 샘플들을 패딩하여 동일한 길이로 맞춥니다.
        """
        result = self._pad_text(batch)

        # 이미지는 전처리에서 모두 같은 크기(512×512)가 되므로 그대로 쌓는다: (B, 3, H, W)
        result["pixel_values"] = torch.stack(
            [sample["pixel_values"] for sample in batch],
            dim=0
        )

        # labels는 학습용 전처리(include_answer=True)에서만 존재한다.
        if "labels" in batch[0]:
            result["labels"] = self._pad_labels(batch)

        return result






