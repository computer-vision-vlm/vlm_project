"""생성 결과에서 채점할 최종 답변을 분리한다."""

POSTPROCESS_VERSION = "qwen-think-final-answer-v1"


def extract_final_answer(text: str) -> str:
    """마지막 </think> 뒤만 사용하고, 미완성 추론 블록은 빈 답변으로 처리한다."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return ""
    return text.strip()
