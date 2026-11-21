"""출처 이름과 해당 Hugging Face 데이터셋 리더를 연결한다."""
from . import clevr, gqa, tallyqa, textvqa, vqav2

SOURCES = {
    "gqa": gqa,
    "vqav2": vqav2,
    "tallyqa": tallyqa,
    "textvqa": textvqa,
    "clevr": clevr,
}
