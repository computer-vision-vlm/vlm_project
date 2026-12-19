"""VQA 원본 문항을 학습 유형에 배정하고, 이미지 ID로 프로젝트 분할을 결정한다."""
import ast
import collections
import hashlib
import re

SPATIAL_RE = re.compile(
    r"\b(left|right|behind|in front|front of|above|below|under|beneath|on top|top of|"
    r"next to|beside|near|inside|outside|between|bottom|top|side of)\b", re.I)


def literal(v):
    """parquet에 문자열로 저장된 python 리터럴(list/dict)을 복원한다."""
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def split_by_hash(key: str, val_ratio: float) -> str:
    """같은 출처와 이미지 ID는 항상 같은 버킷에 배정한다."""
    bucket = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000
    return "val" if bucket < val_ratio * 1000 else "train"


def majority(answers: list[str]) -> str:
    return collections.Counter(a.strip().lower() for a in answers if a and a.strip()).most_common(1)[0][0]


def gqa_type(r: dict) -> str | None:
    """semantic=attr → attribute, semantic=rel + 공간어 → spatial."""
    t = literal(r["types"])
    if t.get("structural") not in ("query", "choose", "verify"):
        return None
    if t.get("semantic") == "attr":
        return "attribute"
    if t.get("semantic") == "rel" and SPATIAL_RE.search(r["question"]):
        return "spatial"
    return None


DIRECTION_ANSWERS = frozenset({"left", "right", "top", "bottom", "front", "back", "above", "below",
                               "middle", "center", "inside", "outside"})


def spatial_answer_kind(answer: str) -> str:
    """공간 문항 정답의 종류. yes/no → yesno, 방향어 → direction, 그 외(물체 이름 등) → object."""
    a = answer.strip().lower()
    if a in ("yes", "no"):
        return "yesno"
    if a in DIRECTION_ANSWERS:
        return "direction"
    return "object"


def vqav2_type(question_type: str, answer: str) -> str | None:
    """'how many' + 숫자 답 → count, 'what color' → attribute."""
    if question_type.startswith("how many"):
        return "count" if answer.isdigit() else None
    if question_type.startswith("what color"):
        return "attribute"
    return None


def clevr_type(question_type: str, question: str) -> str | None:
    """count / query_attribute_* → attribute 또는 spatial(공간어 포함) / exist 중 공간어 포함 → spatial."""
    if question_type == "count":
        return "count"
    if question_type.startswith("query_attribute"):
        return "spatial" if SPATIAL_RE.search(question) else "attribute"
    if question_type == "exist" and SPATIAL_RE.search(question):
        return "spatial"
    return None


def textvqa_answer(r: dict) -> tuple[str, list[str]] | None:
    """10명 응답의 최빈값을 정답으로. 답할 수 없는 문항은 뺀다."""
    answers = [a for a in literal(r["answers"]) if a]
    if not answers:
        return None
    ans = majority(answers)
    if ans in ("unanswerable", "unknown"):
        return None
    return ans, answers
