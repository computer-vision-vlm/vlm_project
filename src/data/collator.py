import torch
from torch.nn.utils.rnn import pad_sequence
from .preprocess import IGNORE_INDEX

class VQACollator:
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
            padding_value=IGNORE_INDEX,
            padding_side=self.padding_side,
        )

    def __call__(self, batch):
        """
        주어진 배치의 샘플들을 패딩하여 동일한 길이로 맞춥니다.
        """
        result = self._pad_text(batch)

        result["pixel_values"] = torch.stack(
            [sample["pixel_values"] for sample in batch],
            dim=0
        )

        if "labels" in batch[0]:
            result["labels"] = self._pad_labels(batch)

        return result






