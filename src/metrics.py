import re
import unicodedata
from collections import defaultdict

import torch
from sklearn.metrics import mean_absolute_error
from torchmetrics.text import CharErrorRate

from .data.postprocess import POSTPROCESS_VERSION, extract_final_answer

NORMALIZATION_VERSION = "canonical-nfkc-casefold-whitespace-v1"
TASK_TYPES = ("count", "attribute", "spatial", "ocr")
NUMBER_WORDS = {
    word: i for i, word in enumerate(
        ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
    )
}


def normalize_answer(text: str) -> str:
    """유니코드·대소문자·공백만 정규화하며 문장 부호는 보존한다."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parse_count(text: str) -> int | None:
    """답 전체가 음이 아닌 정수일 때만 변환한다. 문장 속 숫자는 추출하지 않는다."""
    text = normalize_answer(text)
    if text in NUMBER_WORDS:
        return NUMBER_WORDS[text]
    # "1,000"이나 "2.0"처럼 정수로 표현할 수 있는 답도 허용
    if re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.0+)?", text):
        return int(text.replace(",", "").split(".")[0])
    return None


def edit_distance(reference: str, prediction: str) -> int:
    """문자 삽입·삭제·치환의 Levenshtein 거리. 공백도 문자로 센다."""
    metric = CharErrorRate()
    metric.update(preds=prediction, target=reference)
    return int(metric.errors.item())


def score_prediction(reference: dict, prediction: str) -> dict:
    """문항 하나를 채점한다. 정규화한 예측이 대표 정답과 완전히 같아야 정답이다."""
    task = reference["type"]
    if task not in TASK_TYPES:
        raise ValueError(f"지원하지 않는 평가 유형: {task}")
    # 원본 응답은 기록용으로 보관하고, 채점에는 최종 답변만 사용
    raw_prediction = prediction
    prediction = extract_final_answer(raw_prediction)
    gold = normalize_answer(reference["answer"])
    pred = normalize_answer(prediction)
    result = {**reference, "raw_prediction": raw_prediction, "prediction": prediction, "normalized_answer": gold,
              "normalized_prediction": pred, "correct": pred == gold}
    if task == "count":
        # "two"와 "2"를 같은 답으로 채점하기 위해 정수로 변환
        gold_count, pred_count = parse_count(gold), parse_count(pred)
        if gold_count is None:
            raise ValueError(f"수량 정답을 정수로 변환할 수 없습니다: {reference['answer']!r}")
        result.update(correct=pred_count == gold_count, predicted_count=pred_count,
                      absolute_error=None if pred_count is None else abs(pred_count - gold_count))
    if task == "ocr":
        if not gold:
            raise ValueError("CER를 계산할 OCR 정답은 비어 있으면 안 됩니다.")
        # OCR 문항별로 틀린 정도를 확인할 수 있도록 편집 횟수와 정답 글자 수를 기록
        result.update(character_edits=edit_distance(gold, pred), reference_characters=len(gold))
    return result


def compute_metrics(records: list[dict]) -> dict:
    """채점된 문항들을 유형별로 집계한다: 정확도, 수량 MAE, 문자 EM·CER, Macro·Micro 정확도."""
    if not records:
        raise ValueError("평가할 예측이 없습니다.")
    # 1. 문항 유형별로 예측 결과를 묶어 각각의 지표 계산
    groups = defaultdict(list)
    for record in records:
        groups[record["type"]].append(record)
    by_type = {}
    for task in TASK_TYPES:
        rows = groups.get(task, [])
        if not rows:
            continue
        # 2. 문항별 채점 결과를 합산해 유형별 정확도 계산
        correct = sum(row["correct"] for row in rows)
        accuracy = correct / len(rows)
        score = {"total": len(rows), "correct": correct, "accuracy": accuracy}
        if task == "count":
            # 수량으로 변환한 예측만 MAE 계산에 사용하고, 변환에 실패한 건수는 별도로 기록
            valid = [
                (parse_count(row["normalized_answer"]), row["predicted_count"])
                for row in rows if row["predicted_count"] is not None
            ]
            mae = None
            if valid:
                valid_targets, valid_predictions = zip(*valid)
                mae = float(mean_absolute_error(valid_targets, valid_predictions))
            score.update(mae_valid=mae, valid_numeric_predictions=len(valid),
                         invalid_numeric_predictions=len(rows) - len(valid), numeric_coverage=len(valid) / len(rows))
        if task == "ocr":
            # CER는 모든 OCR 문항의 편집 횟수 합을 정답 글자 수 합으로 나누어 계산
            metric = CharErrorRate().set_dtype(torch.float64)
            metric.update(
                preds=[row["normalized_prediction"] for row in rows],
                target=[row["normalized_answer"] for row in rows],
            )
            score.update(em=accuracy, cer=metric.compute().item(),
                         character_edits=int(metric.errors.item()), reference_characters=int(metric.total.item()))
        by_type[task] = score
    # 3. Macro는 유형별 정확도의 평균, Micro는 전체 문항 중 맞힌 비율
    total_correct = sum(score["correct"] for score in by_type.values())
    return {"normalization": NORMALIZATION_VERSION, "postprocessing": POSTPROCESS_VERSION,
            "reference_policy": "canonical answer only",
            "total": len(records), "macro_accuracy": sum(s["accuracy"] for s in by_type.values()) / len(by_type),
            "micro_accuracy": total_correct / len(records), "by_type": by_type}
