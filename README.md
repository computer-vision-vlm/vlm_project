# computer_vision_vlm

### 전체 동작 과정

```mermaid
flowchart TD
    JSON["JSONL: 이미지 경로 · 질문 · 정답"] --> DS["Dataset.__getitem__(idx)"]
    DS --> IMAGE["이미지 파일 → RGB"]
    DS --> TEXT["질문 · 정답"]
    IMAGE --> IP["이미지 전처리: 크기 조정 · 정규화"]
    TEXT --> TP["채팅 프롬프트 → 토큰화 → 이미지 자리 확장"]
    TP --> MODE{"include_answer"}
    MODE -->|True| TRAIN["정답 + EOS 추가 · labels 생성"]
    MODE -->|False| GEN["프롬프트만 사용 · labels 없음"]
    IP --> SAMPLE["샘플 하나의 딕셔너리"]
    TRAIN --> SAMPLE
    GEN --> SAMPLE
    SAMPLE --> COLLATE["DataLoader가 샘플 목록을 Collator에 전달"]
    COLLATE --> BATCH["패딩 · 이미지 stack → 배치 텐서"]
    BATCH --> VLM["VLM: SigLIP → Projector → 이미지 자리 임베딩 교체"]
    VLM --> LLM["LLM"]
    LLM --> LOSS["forward: labels가 있으면 loss 계산"]
    LLM --> IDS["generate: 새 토큰 ID 생성"]
    IDS --> DECODE["모델 밖에서 batch_decode → 문자열"]
```

전체 흐름을 간단히 쓰면 다음과 같습니다.

```text
원본 데이터 → Dataset + Preprocessor → Collator → 배치 → VLM → 답변 디코딩
```

텍스트 전용 LLM(Qwen3)과 동결된 비전 인코더(SigLIP2)를 직접 설계한 Projector로 연결해 VQA를 수행하는 VLM 프로젝트.
비전 인코더와 LLM은 동결하고, Projector(와 이후 LoRA)만 학습한다.

```
이미지 ──▶ SigLIP2 (동결) ──▶ Projector (학습) ──┐
                                                 ├──▶ 임베딩 병합 ──▶ Qwen3 (동결 / LoRA) ──▶ 답변
질문 ────▶ 채팅 템플릿 ──▶ 토큰화 ──▶ 임베딩 ───┘
```

## 현재 상태

| 항목 | 상태 |
|---|---|
| 모델 모듈 (인코더, Projector, LLM, VLM) | 완료, 실행 검증 |
| 데이터 수집 (`scripts/download_data.py`) | 완료: 학습 32,726 / 검증 3,372 / 테스트 1,800 |
| 전처리·Dataset·Collator | 완료, 실행 검증 |
| 배치 학습 forward / 배치 생성 | 완료, 실행 검증 |
| 학습 스크립트 (`scripts/train.py`) | 예정 (루프는 8절 참고) |
| 평가 스크립트, 지표 (Accuracy / MAE / EM / CER) | 예정 |
| LoRA (실험 C, D) | 예정 |

## 목차

1. [프로젝트 구조](#1-프로젝트-구조)
2. [환경 설정](#2-환경-설정)
3. [데이터 준비](#3-데이터-준비)
4. [전처리: VQAPreprocessor](#4-전처리-vqapreprocessor)
5. [Dataset과 Collator](#5-dataset과-collator)
6. [모델 구성](#6-모델-구성)
7. [VLM 실행 과정](#7-vlm-실행-과정)
8. [학습 루프](#8-학습-루프)
9. [검증 방법](#9-검증-방법)
10. [비전 인코더 교체](#10-비전-인코더-교체)
11. [실험 계획](#11-실험-계획)

---

## 1. 프로젝트 구조

```
computer_vision_vlm/
├── configs/
│   └── a_baseline.yaml        # 모델 이름, dtype, 시스템 프롬프트
├── data/
│   └── vqa/                   # git 제외 (스크립트로 재생성)
│       ├── train.jsonl        # 학습 32,726건
│       ├── val.jsonl          # 검증 3,372건
│       ├── test.jsonl         # 테스트 1,800건 (train/val과 겹치지 않는 별도 세트)
│       ├── stats.json         # train/val 출처·유형별 개수
│       ├── test_stats.json    # test 출처·유형별 개수, 제외 사유
│       └── images/<source>/   # 이미지 15,805장, 2.1GB
├── scripts/
│   └── download_data.py       # HF Hub에서 데이터 수집 → train/val/test JSONL 생성 (한 번에)
├── src/
│   ├── data/
│   │   ├── preprocess.py      # VQAPreprocessor: 이미지·텍스트 → 텐서 (프롬프트 규칙 포함)
│   │   ├── dataset.py         # VQADataset: JSONL 한 줄 → 샘플
│   │   └── collator.py        # VQACollator: 샘플 목록 → 배치
│   ├── models/
│   │   ├── vision_encoder.py  # SigLIP2 (동결)
│   │   ├── projector.py       # 2층 MLP (학습)
│   │   ├── language_model.py  # Qwen3 (동결)
│   │   └── vlm.py             # 세 모듈 결합, 임베딩 병합
│   └── utils.py               # get_device
└── notebooks/
    ├── 00_preprocess.ipynb        # 전처리 단계별 확인 (프롬프트, 자리 확장, 정답 토큰)
    ├── 01_vision_encoder.ipynb    # 인코더 출력 shape, 동결 확인
    ├── 02_language_model.ipynb    # 텍스트 전용 생성 (구버전 API 사용, 갱신 필요)
    └── 03_vlm.ipynb               # 전처리 → DataLoader → VLM 생성 확인
```

## 2. 환경 설정

```bash
git clone https://github.com/computer-vision-vlm/vlm_project.git
```

```bash
uv sync
```

의존성은 torch, transformers, pillow, pyyaml, ipykernel이다. 모델 가중치는 Hugging Face 캐시(`~/.cache/huggingface/hub`)에서 읽는다. 처음 한 번은 터미널에서 받아 두는 편이 빠르다.

```bash
hf download google/siglip2-so400m-patch14-384
```

```bash
hf download Qwen/Qwen3-1.7B
```

`data/vqa/`는 용량 때문에 git에 올리지 않는다. 클론한 뒤 3절의 스크립트로 직접 생성한다.

`configs/a_baseline.yaml`:

```yaml
vision_encoder:
  name: google/siglip2-so400m-patch14-384
  dtype: bfloat16          # Mac(MPS)에서 문제가 있으면 float32

language_model:
  name: Qwen/Qwen3-1.7B
  dtype: bfloat16
  max_new_tokens: 16
  system_prompt: |-
    Answer the question as briefly and accurately as possible.

    Rules:
    - Return only the answer, without explanations or repeating the question.
    - Prefer a single word or a short phrase.
    - Use digits for numerical answers.
    - Answer in the same language as the question.
    - Preserve the original spelling when quoting text.
```

## 3. 데이터 준비

`scripts/download_data.py` 하나가 HF Hub의 공개 데이터셋에서 일부 shard만 받아(약 5GB) 네 유형으로 정리하고 train / val / test를 모두 만든다. 명령 한 줄이면 된다.

```bash
uv run --with pyarrow python scripts/download_data.py
```

스크립트는 세 단계를 이 순서로 실행한다.

| 단계 | 하는 일 | 결과 |
|---|---|---|
| 1. `train` | 출처별 shard에서 train / val 문항을 고른다 | `train.jsonl`, `val.jsonl`, `stats.json` |
| 2. `test` | 1단계가 쓰지 않은 shard(이미지)에서 출처×유형별 200문항, 이미지당 1문항을 고른다. train/val과 같은 이미지 id이거나 내용 해시(dHash, 해밍 거리 4 이하)가 거의 같은 사진은 뺀다 | `test.jsonl`, `test_stats.json` |
| 3. `dedup` | val 중 train과 같은 사진을 쓰는 문항을 뺀다 (출처가 달라도 같은 원본 사진, 예: TallyQA와 GQA가 같은 Visual Genome 사진을 쓰는 경우) | `val.jsonl`, `stats.json` 갱신 |

| 출처 | 유형 | 선별 규칙 | train / val | test |
|---|---|---|---|---|
| GQA | attribute, spatial | `semantic=attr` → 속성, `semantic=rel` + 공간어(left/right/behind…) → 공간 | 공식: val_balanced 이미지 shard 0~2 → train, testdev → val | val_balanced 중 train에 안 쓰인 이미지 |
| VQAv2 | count, attribute | `how many` + 숫자 답 → 수량, `what color` → 속성 | validation shard 0~9, 이미지 id 해시 9:1 | validation shard 10, 11 |
| TallyQA | count | 전부 counting | test shard 0~1, 이미지 해시 9:1 | test shard 2 |
| TextVQA | ocr | 10명 응답의 최빈값을 정답으로 | 공식: train shard 0~3 → train, validation shard 0 → val | validation shard 1 |
| CLEVR | count, attribute, spatial | `question_type`으로 분류 | val shard 0~1, 이미지 해시 9:1 | val shard 2 |

| 유형 | train | val | test |
|---|---|---|---|
| count (수량) | 11,031 | 1,099 | 600 |
| attribute (속성) | 9,914 | 1,074 | 600 |
| spatial (공간) | 7,781 | 800 | 400 |
| ocr (문자) | 4,000 | 399 | 200 |
| 합계 | 32,726 | 3,372 | 1,800 |

- 이미지 수는 train 12,704장, val 1,283장, test 1,800장이다.
- test를 고를 때 train/val과 같은 이미지 id라서 뺀 문항이 2,547개, 내용 해시로 같은 사진이라 뺀 문항이 76개다.
- 3단계 dedup에서 val 35문항(사진 18장)을 뺐다. 3,407개였던 val이 3,372개가 됐다.

자주 쓰는 옵션:

| 옵션 | 설명 |
|---|---|
| `--out data/vqa` | 저장 폴더 |
| `--steps train test dedup` | 일부 단계만 실행 (예: `--steps dedup`). 순서는 항상 train → test → dedup |
| `--overwrite` | 기본은 이미 있는 `train/val/test.jsonl`을 덮어쓰지 않고 멈춘다. 다시 만들려면 이 옵션이나 빈 `--out` 폴더를 쓴다 |
| `--cap`, `--val-cap`, `--test-cap` | 출처×유형별 최대 문항 수 (기본 4000 / 400 / 200) |
| `--sources` | 일부 출처만 (기본: gqa vqav2 tallyqa textvqa clevr) |
| `--*-shards` | 출처별로 train/val에 쓸 shard 수. test는 그 다음 shard를 쓴다 |

재현성: 시드(0)와 이미지 id 해시 분할을 쓰므로 **기본 인자로 빈 폴더에 실행하면 지금과 같은 데이터가 만들어진다.** 단, 다음 경우에는 달라질 수 있다.

- HF 데이터셋 저장소가 업데이트된 경우 (`revision`을 고정하지 않았다)
- `--sources`나 shard 수를 바꾼 경우 (출처 사이에 난수 상태를 이어서 쓴다)
- PNG 원본(CLEVR)은 JPEG로 바꿔 저장하므로, Pillow 버전에 따라 파일 바이트가 조금 다를 수 있다 (화면상 차이는 없다)

JSONL 한 줄의 형식:

```json
{"id": "textvqa_34864", "image": "images/textvqa/c179a1b614a28af0.jpg",
 "question": "where did the live recording take place?", "answer": "carnegie hall",
 "answers": ["carnegie hall", "..."], "type": "ocr", "source": "textvqa", "split": "val"}
```

- `image`는 `data/vqa/` 기준 상대 경로, `answer`는 소문자 학습 타깃(수량은 숫자 문자열), `answers`는 원본 정답 후보(EM 투표·CER 분석용)다.
- 자체 분할한 출처는 이미지 단위로 나눠 train과 val에 같은 이미지가 없다.
- test는 `"split": "test"`, id가 `<source>_test_<qid>` 형식이다.
- 이미지는 모두 `.jpg`로 저장한다. JPEG 원본은 바이트 그대로 두고, PNG 원본(CLEVR)만 JPEG(quality 92)로 바꾼다. Dataset이 열 때 RGB로 바꾸고 processor가 리사이즈·정규화하므로 모델 입력에는 차이가 없다. PNG로 통일해도 화질 이득은 없고 용량만 3~5배 늘어난다.

## 4. 전처리: VQAPreprocessor

`src/data/preprocess.py`. 샘플 하나(이미지, 질문, 정답)를 모델이 받을 텐서로 바꾼다. 프롬프트 규칙은 이 클래스에만 있다.

```python
preprocessor = VQAPreprocessor(tokenizer, image_processor, image_token_id,
                               num_image_tokens, system_prompt="", include_answer=True)
sample = preprocessor(image, question, answer)     # __call__
```

### 4-1. 프롬프트 구성

Qwen3 채팅 템플릿에 system 프롬프트와 user 메시지를 넣는다. user 메시지는 이미지 자리표시자 `<|image_pad|>` 한 개 + 줄바꿈 + 질문이다.

```python
def _build_prompt(self, question: str) -> str:
    messages = []
    if self.system_prompt:
        messages.append({"role": "system", "content": self.system_prompt})
    messages.append({"role": "user", "content": f"{self.image_token}\n" + question})
    return self.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
```

결과 문자열(요약):

```
<|im_start|>system
Answer the question as briefly and accurately as possible. ...<|im_end|>
<|im_start|>user
<|image_pad|>
What color is the cup?<|im_end|>
<|im_start|>assistant
<think>

</think>

```

- `<|image_pad|>`는 Qwen 토크나이저에 이미 들어 있는 특수 토큰(id 151655)이다. 텍스트 전용 모델에서는 쓰이지 않으므로 이미지 자리 표시용으로 빌려 쓴다. vocab을 늘릴 필요가 없다.
- 텍스트 전용 템플릿이라 `content`는 문자열이어야 한다. VLM용 형식(`[{"type": "image"}, ...]`)을 넣으면 내용이 조용히 사라진다.
- `add_generation_prompt=True`로 assistant 턴 시작까지 만들고, `enable_thinking=False`로 빈 `<think>` 블록을 넣어 생성 시 바로 답이 나오게 한다.

### 4-2. 토큰화와 이미지 자리 확장

프롬프트를 토큰화한 뒤 `<|image_pad|>` 한 개를 비전 인코더의 토큰 수만큼 늘린다.

```python
def _expand_image_tokens(self, input_ids):
    if input_ids.count(self.image_token_id) != 1:
        raise ValueError("입력 시퀀스에는 정확히 하나의 이미지 토큰이 있어야 합니다.")
    position = input_ids.index(self.image_token_id)
    return input_ids[:position] + [self.image_token_id] * self.num_image_tokens + input_ids[position + 1:]
```

```
[system 66토큰][<|im_start|>user\n][<|image_pad|> × 729][\n질문<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n]
                                    └── 나중에 VLM이 이미지 임베딩으로 교체 ──┘
```

"What color is the cup?" 기준으로 템플릿 적용 직후 86토큰, 확장 후 814토큰이다.

### 4-3. 정답 붙이기와 label 마스킹

`include_answer=True`일 때만 실행된다. 정답을 토큰화하고 eos(`<|im_end|>`, id 151645)를 붙여 프롬프트 뒤에 잇는다. `labels`는 프롬프트 구간을 전부 `-100`으로 가리고 정답+eos만 남긴다. `-100`은 HF loss 계산에서 무시되는 값이다.

```python
def _encode_answer(self, answer: str):
    answer_ids = self.tokenizer(answer, add_special_tokens=False).input_ids
    return answer_ids + [self.tokenizer.eos_token_id]

def preprocess_text(self, question, answer=None):
    prompt = self._build_prompt(question)
    prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
    prompt_ids = self._expand_image_tokens(prompt_ids)

    input_ids, labels = prompt_ids, None
    if self.include_answer:
        answer_ids = self._encode_answer(answer)
        input_ids = prompt_ids + answer_ids
        labels = torch.tensor([IGNORE_INDEX] * len(prompt_ids) + answer_ids, dtype=torch.long)

    result = {"input_ids": torch.tensor(input_ids, dtype=torch.long),
              "attention_mask": torch.ones(len(input_ids), dtype=torch.long)}
    if labels is not None:
        result["labels"] = labels
    return result
```

```
input_ids : [ 프롬프트 814개 ][ red ][ <|im_end|> ]      길이 816
labels    : [ -100 × 814     ][ red ][ <|im_end|> ]      ← 이 두 토큰만 loss
```

eos까지 label에 넣는 이유는 "답을 말한 뒤 멈추는 것"도 학습시켜야 하기 때문이다. 없으면 생성 때 `max_new_tokens`를 다 채울 때까지 이어 쓴다.

### 4-4. 이미지 전처리

```python
def preprocess_image(self, image):
    return self.image_processor(image, return_tensors="pt").pixel_values.squeeze(0)   # [3, 384, 384]
```

### 4-5. 두 가지 모드

모드는 정답 유무가 아니라 생성자의 `include_answer`가 결정한다. val.jsonl에도 정답이 들어 있으므로 "정답이 있어도 붙이지 않는" 모드가 따로 필요하다.

| | `include_answer=True` (학습, 검증 loss) | `include_answer=False` (생성) |
|---|---|---|
| `input_ids` | 프롬프트 + 정답 + eos | 프롬프트만 |
| `labels` | 프롬프트 -100, 정답+eos는 실제 id | 없음 |
| `attention_mask` | 전부 1 | 전부 1 |
| `pixel_values` | [3, 384, 384] | [3, 384, 384] |
| 넘어온 `answer` | 필수 | 무시 |

## 5. Dataset과 Collator

역할 분담은 PyTorch 관례를 따른다.

- **Dataset**: `__len__`으로 샘플 수를 알려주고 `__getitem__(idx)`로 샘플 하나를 완성된 텐서로 돌려준다.
- **DataLoader**: 가져올 순서와 배치 크기, 워커를 관리하고 샘플 목록을 `collate_fn`에 넘긴다.
- **Collator**: 여러 샘플이 모여야 할 수 있는 일(패딩, stack)만 한다.

`num_workers > 0`이면 Dataset과 Collator 모두 워커 프로세스에서 실행된다. 그래서 둘 다 모델 객체를 들지 않고 tokenizer, processor, 숫자, 문자열만 가진다.

### VQADataset (`src/data/dataset.py`)

JSONL을 메모리에 들고 있다가 접근 시점에 이미지를 열고 전처리기를 호출한다.

```python
class VQADataset(Dataset):
    def __init__(self, jsonl_path, preprocessor):
        self.jsonl_path = Path(jsonl_path)
        self.image_root = self.jsonl_path.parent
        self.preprocessor = preprocessor
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        image_path = self.image_root / row["image"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        return self.preprocessor(image=image, question=row["question"], answer=row.get("answer", None))
```

`self.data[idx]`에 `type`, `answer`, `id`가 남아 있어 평가 때 조회한다. 일부만 쓸 때는 `torch.utils.data.Subset(dataset, range(n))`으로 감싼다.

### VQACollator (`src/data/collator.py`)

길이가 다른 `input_ids`·`attention_mask`·`labels`를 배치 내 최대 길이로 패딩하고 이미지를 `stack`한다. `__call__`을 구현해 DataLoader가 함수처럼 부를 수 있다.

```python
class VQACollator:
    def __init__(self, tokenizer, max_length, padding_side="right"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.padding_side = padding_side

    def _pad_text(self, samples):          # tokenizer.pad: input_ids는 pad_token_id, attention_mask는 0
        features = [{"input_ids": s["input_ids"].tolist(),
                     "attention_mask": s["attention_mask"].tolist()} for s in samples]
        return dict(self.tokenizer.pad(features, padding=True, max_length=self.max_length,
                                       return_tensors="pt", padding_side=self.padding_side))

    def _pad_labels(self, samples):        # pad_sequence: labels는 -100
        return pad_sequence([s["labels"] for s in samples], batch_first=True,
                            padding_value=IGNORE_INDEX, padding_side=self.padding_side)

    def __call__(self, batch):
        result = self._pad_text(batch)
        result["pixel_values"] = torch.stack([s["pixel_values"] for s in batch], dim=0)
        if "labels" in batch[0]:
            result["labels"] = self._pad_labels(batch)
        return result
```

| 입력 (샘플 4개 각각) | 처리 | 출력 (배치 1개) |
|---|---|---|
| `input_ids` [823], [816], … | pad 토큰(`<\|endoftext\|>`, 151643)으로 채움 | `[4, 833]` |
| `attention_mask` | 채운 자리 0 | `[4, 833]` |
| `labels` | 채운 자리 -100 | `[4, 833]` |
| `pixel_values` [3, 384, 384] | 크기가 같아 `stack`만 | `[4, 3, 384, 384]` |

반환 dict의 키는 `VLM.forward` 인자명과 같아 `vlm(**batch)`로 바로 넘긴다.

주의: `max_length`는 현재 길이 제한으로 동작하지 않는다. `padding=True`는 "배치 내 최장 길이" 전략이라 `tokenizer.pad`가 `max_length`를 무시한다(`max_length=100`을 줘도 `[2, 823]`이 그대로 나온다). 지금 입력은 약 830토큰이라 `None`으로 둔다.

### 패딩 방향

| 용도 | `padding_side` | 이유 |
|---|---|---|
| 학습 (forward + loss) | `right` | 패딩은 `attention_mask=0`, `labels=-100`으로 완전히 제외되므로 어느 쪽이든 되고, 오른쪽이 읽기 쉽다 |
| 생성 (generate) | `left` (필수) | 생성은 시퀀스 마지막 위치에서 다음 토큰을 예측한다. 오른쪽에 패딩이 있으면 짧은 샘플은 PAD 뒤에서 이어 쓰게 된다 |

```
오른쪽 패딩으로 생성 (잘못됨)                 왼쪽 패딩으로 생성 (올바름)
A: [프롬프트 A … assistant\n][PAD][PAD]      A: [PAD][PAD][프롬프트 A … assistant\n]
B: [프롬프트 B ………… assistant\n]             B: [프롬프트 B ………… assistant\n]
                              ↑ A는 PAD                                       ↑ 둘 다 실제 끝
```

방향은 토크나이저 상태를 바꾸지 않고 Collator 인자로만 지정한다.

### 사용

```python
image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
common = dict(tokenizer=tokenizer, image_processor=vision_encoder.processor, image_token_id=image_token_id,
              num_image_tokens=vision_encoder.num_tokens, system_prompt=llm.config.system_prompt)

train_loader = DataLoader(VQADataset("data/vqa/train.jsonl", VQAPreprocessor(**common, include_answer=True)),
                          batch_size=8, shuffle=True, num_workers=4,
                          collate_fn=VQACollator(tokenizer, max_length=None, padding_side="right"))

gen_loader = DataLoader(VQADataset("data/vqa/val.jsonl", VQAPreprocessor(**common, include_answer=False)),
                        batch_size=16, shuffle=False, num_workers=4,
                        collate_fn=VQACollator(tokenizer, max_length=None, padding_side="left"))
```

`num_workers > 0`은 macOS/Windows(spawn)에서 `if __name__ == "__main__":` 가드가 필요하다. 노트북에서는 `num_workers=0`으로 둔다.

## 6. 모델 구성

### VisionEncoder (`src/models/vision_encoder.py`)

SigLIP 비전 타워만 로드하고 동결한다. 출력은 마지막에서 두 번째 층의 패치 토큰(LLaVA 관례)이다. 토큰 수와 차원은 모델 config에서 계산하므로 하드코딩된 크기가 없다.

```python
self.model = SiglipVisionModel.from_pretrained(config.name, dtype=getattr(torch, config.dtype))
self.processor = AutoImageProcessor.from_pretrained(config.name)
self.model.requires_grad_(False)
self.train(mode=False)
self.hidden_size = self.model.config.hidden_size                                        # 1152
self.num_tokens = (self.model.config.image_size // self.model.config.patch_size) ** 2   # (384 // 14)^2 = 729

def train(self, mode=True):          # 상위 모듈이 .train()을 불러도 인코더는 eval 유지
    super().train(mode)
    self.model.eval()
    return self

@torch.no_grad()
def forward(self, pixel_values):     # [B, 3, 384, 384] → [B, 729, 1152]
    pixel_values = pixel_values.to(device=self.model.device, dtype=self.model.dtype)
    outputs = self.model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
    return outputs.hidden_states[-2]
```

### Projector (`src/models/projector.py`)

유일하게 학습되는 모듈. LLaVA-1.5 방식 2층 MLP로, 비전 특징(1152)을 LLM 임베딩 차원(2048)으로 사상한다. 항상 fp32로 둔다.

```python
self.projection = nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim))
# 1152 → 2048 → 2048, 파라미터 6,557,696개
```

### LanguageModel (`src/models/language_model.py`)

Qwen3를 로드하고 동결한다. 임베딩 조회, forward, greedy generate만 감싼다. 프롬프트 구성은 `VQAPreprocessor`로 옮겼으므로 여기에는 없다.

```python
IMAGE_PLACEHOLDER = "<|image_pad|>"

def embed(self, input_ids):                       # [B, L] → [B, L, 2048]
    return self.model.get_input_embeddings()(input_ids)

def forward(self, inputs_embeds, attention_mask, labels=None):
    return self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, return_dict=True)

@torch.inference_mode()
def generate(self, inputs_embeds, attention_mask, **kwargs):
    return self.model.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                               max_new_tokens=kwargs.pop("max_new_tokens", self.config.max_new_tokens),
                               do_sample=False, num_beams=1, pad_token_id=self.tokenizer.pad_token_id, **kwargs)
```

`inputs_embeds`로 generate하면 반환값에는 새로 생성된 토큰만 담긴다.

### VLM (`src/models/vlm.py`)

세 모듈을 묶고, 텍스트 임베딩의 `<|image_pad|>` 자리를 이미지 임베딩으로 바꾼다. HF의 LLaVA, PaliGemma, Qwen2-VL 구현과 같은 방식(`input_ids == image_token_id` 마스크 + 개수 검사 + `masked_scatter`)이다.

```python
def _build_embeddings(self, pixel_values, input_ids):
    llm = self.language_model
    embedding_weight = llm.model.get_input_embeddings().weight

    # 1. 이미지 → SigLIP → (Projector dtype으로 변환) → Projector → (LLM dtype으로 변환)
    image_features = self.vision_encoder(pixel_values)                          # [B, 729, 1152]
    projector_weight = next(self.projector.parameters())
    image_features = image_features.to(device=projector_weight.device, dtype=projector_weight.dtype)
    image_embeds = self.projector(image_features).to(device=embedding_weight.device,
                                                     dtype=embedding_weight.dtype)   # [B, 729, 2048]

    if input_ids.shape[0] != image_embeds.shape[0]:
        raise ValueError("이미지와 텍스트의 배치 크기가 다릅니다.")

    # 2. 텍스트 임베딩과 이미지 자리 마스크
    text_embeds = llm.embed(input_ids)                                           # [B, L, 2048]
    image_token_mask = (input_ids == self.image_token_id)                        # [B, L] bool

    # 3. 자리 수 검사: 샘플마다 정확히 num_tokens개
    image_token_counts = image_token_mask.sum(dim=1)
    if not torch.all(image_token_counts == image_embeds.shape[1]):
        raise ValueError("각 샘플의 이미지 자리 수가 실제 이미지 특징 토큰 수와 다릅니다.")

    # 4. True 위치를 행 순서대로 image_embeds로 채움
    return text_embeds.masked_scatter(image_token_mask.unsqueeze(-1), image_embeds.reshape(-1))

def forward(self, pixel_values, input_ids, attention_mask, labels=None):
    inputs_embeds = self._build_embeddings(pixel_values, input_ids)
    return self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)

@torch.inference_mode()
def generate(self, pixel_values, input_ids, attention_mask, **kwargs):
    input_embeds = self._build_embeddings(pixel_values, input_ids)
    return self.language_model.generate(inputs_embeds=input_embeds, attention_mask=attention_mask,
        max_new_tokens=kwargs.pop("max_new_tokens", self.language_model.config.max_new_tokens), **kwargs)
```

- `masked_scatter`는 마스크가 True인 위치를 행 우선 순서로 채우므로 샘플 i의 729개 자리에 `image_embeds[i]`가 순서대로 들어간다.
- 자리 수 검사는 필수다. `masked_scatter`는 자리가 모자라면 에러 없이 일부만 채운다.
- dtype은 인코더·LLM이 bf16, Projector가 fp32여도 경계마다 변환하므로 섞여도 된다.

### 조립

```python
vision_encoder = VisionEncoder(VisionEncoderConfig(**config["vision_encoder"]))
llm = LanguageModel(LanguageModelConfig(**config["language_model"]))
torch.manual_seed(0)                                                  # A baseline 재현용
projector = Projector(vision_encoder.hidden_size, llm.hidden_size)
image_token_id = llm.tokenizer.convert_tokens_to_ids(llm.IMAGE_PLACEHOLDER)   # 151655
vlm = VLM(vision_encoder, projector, llm, image_token_id).to(device)
```

`image_token_id`는 여기서 한 번만 정수로 바꾸고, VLM과 VQAPreprocessor 양쪽에 같은 값을 넘긴다.

## 7. VLM 실행 과정

`train.jsonl`의 첫 샘플(TextVQA, 질문 "what is the name of the conference?", 정답 "drones and aerial robotics conference")이 지나가는 경로. yaml의 시스템 프롬프트와 so400m-384 기준 실측값이다.

| 단계 | 담당 | 결과 |
|---|---|---|
| 1 | Dataset | PIL 이미지(1024×683, RGB), 질문, 정답 |
| 2 | Preprocessor (이미지) | `pixel_values` [3, 384, 384] |
| 3 | Preprocessor (텍스트) | 템플릿 적용 → 88토큰 (이미지 자리 1개) |
| 4 | Preprocessor (텍스트) | 자리 확장 → 프롬프트 816토큰 |
| 5 | Preprocessor (학습만) | 정답 6토큰 + eos → `input_ids` [823], `labels` 앞 816개 -100 |
| 6 | Collator | 배치 최장 길이로 패딩 → `[4, 833]`, 이미지 `[4, 3, 384, 384]` |
| 7 | VLM | `embed(input_ids)` → 729자리 치환 → Qwen3 forward → loss (학습) / 토큰 생성 (추론) |

1~6단계는 DataLoader 워커(CPU)에서, 7단계는 GPU에서 실행된다. 학습 가능한 가중치(Projector)는 7단계에서 처음 개입한다.

### 학습 forward

```python
batch = {k: v.to(device) for k, v in batch.items()}   # pixel_values, input_ids, attention_mask, labels
out = vlm(**batch)
out.loss.backward()                                    # grad는 projector에만 쌓인다
```

HF 모델이 `labels`를 내부에서 한 칸 shift하고 `-100`을 제외한 위치(정답+eos)의 cross-entropy 평균을 돌려준다.

### 추론 generate

```python
gen_pre = VQAPreprocessor(**common, include_answer=False)
sample = gen_pre(image, "What color is the cup?")                       # labels 없음
batch = VQACollator(tokenizer, max_length=None, padding_side="left")([sample])
out_ids = vlm.generate(**{k: v.to(device) for k, v in batch.items()})   # [1, T] 새 토큰만
answer = tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
```

디코딩과 후처리(소문자, 구두점 제거, `</think>` 제거 등)는 모델 밖에서 한다. `skip_special_tokens=True`는 `<|im_end|>` 같은 특수 토큰만 지우고 `</think>`는 남기므로 평가용 정규화에서 처리한다. 원문 출력을 보존해 두면 평가 규칙을 바꿔도 재추론 없이 점수를 다시 낼 수 있다.

### 학습·추론의 차이는 두 지점뿐

- 전처리 5단계: 정답을 붙이느냐 (`include_answer`)
- Collator 6단계: 어느 쪽에 패딩하느냐 (`padding_side`)

나머지 경로가 같으므로 학습 때 본 프롬프트와 추론 프롬프트가 어긋날 여지가 없다.

## 8. 학습 루프

저장·스케줄러 없이 루프만 보면 다음과 같다. `scripts/train.py`로 옮길 때 grad accumulation, warmup + cosine 스케줄, 검증 loss, 로그·저장을 붙인다.

```python
params = [p for p in vlm.parameters() if p.requires_grad]   # projector만 (C/D에서 LoRA를 붙이면 자동 포함)
optimizer = torch.optim.AdamW(params, lr=1e-3)

vlm.train()
for epoch in range(EPOCHS):
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = vlm(**batch).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
```

- `vlm.train()`을 불러도 `VisionEncoder.train()` 오버라이드 때문에 SigLIP은 eval로 남는다.
- 인코더 forward는 `no_grad`라 활성값을 저장하지 않고, LLM은 `requires_grad=False`라 기울기를 저장하지 않는다. 역전파는 LLM을 통과해 projector에서 끝난다.
- 저장할 때는 `vlm.projector.state_dict()`(와 LoRA adapter)만 저장한다. 인코더와 LLM 원본은 저장하지 않는다.
- HF `Trainer`로도 돌릴 수 있지만(`remove_unused_columns=False`, 전체 모델 저장 방지 필요), 무엇을 동결하고 학습하는지가 코드에 드러나도록 직접 작성한 루프를 쓴다. `SFTTrainer`는 자체 전처리를 강제해 이 구조와 맞지 않는다.

동작 확인 결과(Qwen3-0.6B, fp32, MPS, 학습 16샘플, 배치 4, grad accumulation 2): step 1 loss 16.33 → step 2 loss 6.50, 검증 loss 4.00.

## 9. 검증 방법

각 단계가 올바른지 확인할 때 쓰는 점검 항목.

```python
# 전처리: 이미지 자리 수와 label 구간
batch = collator([train_dataset[0], train_dataset[1]])
(batch["input_ids"] == image_token_id).sum(dim=1)                   # tensor([729, 729])
tokenizer.decode(batch["labels"][0][batch["labels"][0] != -100])    # '정답<|im_end|>'

# 동결: 학습 대상이 projector뿐인지
[n for n, p in vlm.named_parameters() if p.requires_grad]            # 전부 projector.*

# 왼쪽 패딩: 배치 생성 == 단일 생성
batched = vlm.generate(**collate_left([s0, s1]))
single = [vlm.generate(**collate_left([s])) for s in (s0, s1)]       # 디코드 결과가 같아야 함

# 학습: 배치 loss == 단일 loss 평균 (정답 토큰 수가 같을 때)
```

확인된 결과(Qwen3-0.6B, fp32, MPS):

| 검사 | 결과 |
|---|---|
| 학습 배치 모양 | `input_ids` [4, 833], `pixel_values` [4, 3, 384, 384] |
| 이미지 자리 수 | 샘플당 729 |
| label 구간 | 정답 + `<\|im_end\|>`만 |
| 학습 loss / grad | 14.28 / projector에만 |
| 배치 loss vs 단일 loss 평균 | 13.155 = 13.155 |
| 배치 생성 vs 단일 생성 (왼쪽 패딩) | 일치 |
| 오른쪽 패딩으로 배치 생성 | 짧은 샘플만 결과가 달라짐 (잘못된 설정임을 확인) |
| 자리 수가 모자랄 때 | `ValueError`로 중단 |
| DataLoader 워커 (`num_workers=2`) | 정상 |

학습 전 Projector는 랜덤 초기화라 생성 결과가 의미 없는 문자열이거나 빈 문자열인 것이 정상이다.

## 10. 비전 인코더 교체

SigLIP 계열 안에서는 yaml의 `vision_encoder.name`만 바꾸면 된다. 크기 관련 값이 전부 인코더 config에서 파생되기 때문이다.

```
num_tokens  = (image_size // patch_size) ** 2   → Preprocessor가 그 수만큼 자리 확장
hidden_size = config.hidden_size               → Projector(input_dim)
processor   = AutoImageProcessor(name)         → 입력 해상도 자동 리사이즈
```

| | so400m-patch14-384 (기본) | base-patch16-224 (교체 검증) |
|---|---|---|
| `pixel_values` | [B, 3, 384, 384] | [B, 3, 224, 224] |
| 인코더 출력 | [B, 729, 1152] | [B, 196, 768] |
| Projector 입력 차원 | 1152 | 768 |

전처리와 인코더의 토큰 수가 어긋나면 `vlm.py`의 자리 수 검사가 `ValueError`를 낸다.

코드 수정이 필요한 경우:

| 교체 대상 | 문제 | 수정 |
|---|---|---|
| CLIP | `SiglipVisionModel`로 로드 불가, 출력 첫 토큰이 CLS | `CLIPVisionModel`로 로드, `hidden_states[-2][:, 1:]` |
| DINOv2 | CLS (+ register 토큰) | `AutoModel`, 앞쪽 prefix 토큰 제거 |
| SigLIP2 NaFlex | 이미지마다 토큰 수가 달라짐 | 고정 토큰 수 구조와 맞지 않음. 고정 해상도 변형 사용 |

인코더를 바꾸면 Projector 입력 차원이 달라지므로 학습한 `projector.pt`는 재사용할 수 없다. 인코더 비교 실험은 인코더마다 B를 따로 돌린다.

## 11. 실험 계획

| 실험 | Projector | LoRA | 비고 |
|---|---|---|---|
| A | 랜덤 초기화 (seed 0) | 없음 | 학습 없는 baseline |
| B | 학습 | 없음 | `lr=1e-3` |
| C | B 가중치 고정 | 학습 | |
| D | B 가중치에서 계속 학습 | 학습 | |

A~D 모두 같은 `val.jsonl`로 평가한다. 평가 지표는 유형별로 count = Accuracy / MAE, attribute·spatial = Accuracy, ocr = EM / CER.

사전학습 VLM, 사전학습된 Projector·멀티모달 LoRA 가중치, 최종 답변용 외부 VLM API는 사용하지 않는다.

다음 작업 순서:

1. `scripts/train.py`: 8절 루프에 설정 파일, 스케줄러, 검증 loss, 로그(`train_log.jsonl`), `projector.pt` 저장 추가
2. `scripts/evaluate.py`와 `src/metrics.py`: 왼쪽 패딩 생성 → 정규화 → 유형별 지표
3. A, B 평가 후 `peft`로 LoRA를 붙여 C, D 진행
