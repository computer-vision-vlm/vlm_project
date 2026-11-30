# VLM 모델 교체·학습·평가 가이드

> **목적:** 팀 GitHub의 기존 VLM 프로젝트에서 모델 조합을 선택하고, 설정을 복사·수정한 뒤 A/B/C/D 실험을 실행하여 **비교 가능한 결과**를 남기는 작업 안내서.
>
> 이 파일은 **실행 절차 중심**으로 구성했다. 원본 `README.md`는 프로젝트의 개념과 내부 구조를 설명하는 문서로 유지한다. 다른 팀원이 Notebook의 학습 구현을 직접 수정하더라도, 이 문서의 **경로 규칙·평가 형식·제출 기준**을 따를 수 있다.

## 빠른 시작 — 전체 흐름

1. **모델 조합 선택:** Vision Encoder 한 종류와 LLM 한 종류를 정하고 실험 ID를 부여한다.
2. **설정 복사:** `configs/`의 기존 YAML을 `configs/experiments/<실험ID>/`에 복사한다.
3. **모델·경로 수정:** YAML의 모델 ID와 A/B/C/D 출력 경로, Notebook의 `CONFIG_FILE`을 설정한다.
4. **동작 검증:** 모델 로딩 → 이미지 토큰/Projector 차원 → 작은 배치의 Forward/Backward 순서로 확인한다.
5. **A 평가, B 학습, C/D 학습:** C와 D는 **서로가 아닌 동일한 B 체크포인트**에서 시작한다.
6. **결과 확인:** `val_metrics.json`, `run_info.json`, Projector와 Adapter 저장 여부를 검사한다.
7. **결과 집계:** 프로젝트 루트에서 `python scripts/aggregate_result.py --all`을 실행한다.
8. **GitHub 공유:** 재현에 필요한 코드·YAML·평가 요약을 올리고, 대형 데이터와 모델 가중치는 공유 정책을 확인한다.

> **기준 사례:** SigLIP2 Base 224 + Qwen3-1.7B의 A/B/C/D 전체 검증을 완료했다. 팀 **원본** 모델은 SigLIP2 SO400M 512 + Qwen3-4B이므로 두 조합을 혼동하지 않는다.

---

## 1. 모델 조합 정하기

### 1.1. 모델 후보

| 구분 | 예시 모델 | 코드 수정 범위 | 참고 |
|---|---|---|---|
| Vision | `google/siglip2-base-patch16-224` | 기존 SigLIP2 경로에서 설정 변경 중심 | 경량 기준 사례, 이미지 패치 토큰 196개 |
| Vision | `google/siglip2-so400m-patch16-512` | 기존 SigLIP2 경로에서 설정 변경 중심 | 팀 원본, 이미지 패치 토큰 1,024개, 고용량 |
| Vision | SigLIP2의 다른 해상도/규모 | 체크포인트 호환성 및 이미지 토큰 수 검증 | 모델 ID가 실제로 존재하는지 확인 |
| Vision | CLIP ViT, DINOv2 | **Python 어댑터 구현 필요** | 로딩·전처리·패치 특징·CLS 토큰 정책 확인 |
| LLM | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B` | 기존 Qwen3 구현에서 설정 변경 중심 | Hidden Size, 메모리와 추론 설정 확인 |
| LLM | SmolLM2, TinyLlama 계열 | **Python 어댑터 구현 필요** | Tokenizer, Chat Template, 이미지 자리 토큰, LoRA 모듈 확인 |

**중요:** 다른 계열을 추천 후보로 적었다고 해서 기존 저장소가 해당 계열을 이미 지원한다는 뜻은 아니다. 지원 여부는 모델 로딩과 최소 Forward/Backward 시험으로 검증한다.

### 1.2. 실험을 공정하게 설계하는 방법

- **Vision Encoder 비교:** LLM, 데이터 분할, Projector 설계 원칙, 평가 방식 등을 가능한 한 고정한다.
- **LLM 비교:** Vision Encoder와 데이터·평가 방식을 고정한다. LLM Hidden Size가 바뀌면 Projector 출력 차원도 바뀐다.
- **모델 규모 비교:** Batch Size, GPU, 토큰 수에 따른 계산량의 차이를 기록한다. 서로 다른 GPU에서 측정한 학습 시간만으로 모델 효율을 단정하지 않는다.
- **A는 무작위 Projector:** Seed와 평가 설정을 명시한다. 랜덤 초기화 결과만으로 모델의 성능을 판단하지 않는다.
- **B와 C/D의 학습량은 다름:** 원본 절차는 B 최대 3 Epoch, C/D 각 1 Epoch이다. B→C/D 성능 차이에는 추가 학습 효과도 포함되므로 해석에 주의한다.

### 1.3. 실험 ID

`siglip2_base224_qwen3_17b`, `clip_vitb16_qwen3_17b` 등 영문 소문자·숫자·밑줄 중심으로 정한다. **모델 조합이 다르면 다른 ID**를 쓴다. 같은 조합에서 학습 방법·데이터 분할·Seed가 달라지는 반복 실험도 `..._seed1`, `..._dataset_v2` 등으로 구별한다.

---

## 2. 환경과 데이터 준비

원본 프로젝트는 Python/uv 기반이며, Notebook은 프로젝트의 `.venv` 커널에서 실행한다. 설치·데이터 수집 스크립트가 변경되었을 수 있으므로 기존 `README.md`와 현재 브랜치의 파일을 함께 확인한다.

```powershell
cd D:\vlmproject
uv sync
uv run --with pyarrow python scripts/download_data.py
```

데이터 생성 뒤 기본 경로는 `data/vqa/train.jsonl`, `data/vqa/val.jsonl`, `data/vqa/test.jsonl`이다. 원본 프로젝트는 GQA·VQAv2·TallyQA·TextVQA·CLEVR을 공통 VQA 형태로 통합한다. **개인이 별도로 다운로드한 CLEVR 폴더는 필수 구성 요소가 아니다.** 실제 스크립트의 실행 환경 및 데이터 이용 조건은 확인해야 한다.

로컬의 성공 사례에서는 Train 54,726건, Validation 3,372건이 사용되었다. 다른 팀원은 파일이 같은 이름이어도 내용이 다른지 `val_metrics.json`의 **`metadata.dataset_sha256`**로 확인한다. 새 모델을 비교할 때는 우선 동일한 검증 분할을 사용한다. 최종 모델 비교에는 따로 보관한 Test 데이터 사용을 권장한다.

**준비 점검:** Python 인터프리터가 `.venv`인지, GPU 및 BF16이 지원되는지, 데이터의 이미지 경로가 실제로 유효한지, Hugging Face 모델 다운로드 권한이 있는지 확인한다.

---

### Notebook 구성 및 선택 방법

프로젝트에는 팀 원본 Notebook과 경량 모델 실험용 Notebook이 함께 제공된다. 두 버전은 기본 학습 목적은 같지만, 설정 파일 참조와 일부 선택적 실행 기능이 다를 수 있다.

| Notebook | 역할 |
|---|---|
| `00_preprocess.ipynb` | 이미지·질문·정답의 전처리 과정 확인 |
| `01_vision_encoder.ipynb` | 비전 인코더 출력 특징 및 동결 상태 확인 |
| `02_language_model.ipynb` | LLM의 텍스트 생성 동작 확인 |
| `03_vlm.ipynb` | Vision Encoder, Projector, LLM 연결 확인 |
| `03_a_baseline.ipynb` | 팀 원본 A 평가 |
| `03_b_alignment.ipynb` | 팀 원본 B Projector 정렬 학습 |
| `03_c_lora.ipynb` | 팀 원본 C LoRA 추가 학습 |
| `03_d_joint.ipynb` | 팀 원본 D 공동 학습 |
| `03_*_local.ipynb` | 경량 모델 조합을 실제 학습·평가한 사례 |
| `checkpoint_reload_smoke.ipynb` | 저장한 체크포인트와 LoRA Adapter의 재로딩 검사 |

#### 원본과 Local Notebook의 구분

원본 Notebook은 팀 프로젝트에서 제공한 학습 및 모델 저장 절차를 보존하는 용도다.

Local Notebook은 SigLIP2 Base 224 + Qwen3-1.7B 조합을 대상으로 수행한 경량 실험 사례이며, 일부 Hugging Face Hub 업로드 단계를 제외하고 로컬 결과 저장을 중심으로 구성하였다.

새로운 모델 조합을 실험할 때는 원본 Notebook 또는 Local Notebook 중 목적에 적합한 파일을 복사하여 사용할 수 있다. 원본 파일을 직접 덮어쓰는 것보다는 별도 실험용 복사본을 만드는 것을 권장한다.

#### 실행 전 반드시 확인할 사항

1. Notebook의 `CONFIG_FILE`이 사용하려는 YAML을 가리키는지 확인한다.
2. 모델 이름과 데이터 경로가 해당 실험과 일치하는지 확인한다.
3. B의 `projector_path`는 저장 위치이며, C와 D의 `projector_path`는 동일한 B 체크포인트를 불러오는 경로임을 확인한다.
4. 이전 실험의 `output_dir`을 재사용해 결과를 덮어쓰지 않도록 한다.
5. 각 Notebook은 독립된 커널에서 실행하며, 이전 실험의 GPU 메모리가 해제되었는지 확인한다.

**주의:** Local Notebook은 모든 다른 모델 계열과의 호환성이 검증된 범용 실행 파일이 아니다. 다른 계열의 Vision Encoder 또는 LLM을 사용하는 경우 관련 모델 로딩·전처리·입력 결합 코드를 추가로 수정해야 할 수 있다.


## 3. YAML 복사·관리

### 3.1. 권장 구조 — 원본은 그대로 둔다

```text
configs/
├── a_baseline.yaml            # 기존 설정: 다른 초기 실습 Notebook도 참조
├── b_alignment.yaml           # 팀 원본 B
├── c_lora.yaml                # 팀 원본 C
├── d_joint.yaml               # 팀 원본 D
└── experiments/
    └── siglip2_base224_qwen3_17b/
        ├── a.yaml
        ├── b.yaml
        ├── c.yaml
        └── d.yaml
```

`a_baseline.yaml`은 `00_preprocess`, `01_vision_encoder`, `02_language_model` 등의 Notebook에서도 참조한다. **공용 원본을 이동·덮어쓰기보다 복사본을 만드는 방식**을 권장한다.

예시(PowerShell, 프로젝트 루트에서):

```powershell
$exp = "siglip2_base224_qwen3_17b"
New-Item -ItemType Directory -Force "configs/experiments/$exp" | Out-Null
Copy-Item configs/a_baseline.yaml "configs/experiments/$exp/a.yaml"
Copy-Item configs/b_alignment.yaml "configs/experiments/$exp/b.yaml"
Copy-Item configs/c_lora.yaml "configs/experiments/$exp/c.yaml"
Copy-Item configs/d_joint.yaml "configs/experiments/$exp/d.yaml"
```

위 명령은 **복사만** 한다. 모델명, 학습 옵션, 체크포인트 경로는 복사 후 직접 맞춰야 한다. 실제 경량 실험 설정을 보존하고 싶다면 `*_local.yaml`에서 복사하되, 현재 파일의 Batch Size·Worker가 과거 실행 설정과 다를 수 있으므로 `outputs/*/config.yaml`의 실행 당시 값을 확인한다.

### 3.2. 단계별 필수 경로

새 실험의 출력은 **한 모델 조합 아래 A/B/C/D로 분리하는 구조**를 권장한다. 자동 집계가 이 구조를 인식한다.

```text
outputs/
└── <실험ID>/
    ├── a/
    ├── b/
    ├── c/
    └── d/
```

각 설정의 **최상위 키**에 아래와 같이 기록한다(`...`은 다른 설정 유지의 의미이며 YAML에 문자 그대로 적지 않는다).

**A / `a.yaml`**
```yaml
output_dir: outputs/siglip2_base224_qwen3_17b/a
```

**B / `b.yaml`** — `output_dir`은 필수가 아니다. **`projector_path`의 부모 폴더**에 체크포인트와 학습·평가 기록을 함께 저장한다.
```yaml
projector_path: outputs/siglip2_base224_qwen3_17b/b/projector.pt
```

**C / `c.yaml`** — B의 Projector를 읽고, C의 LoRA와 Projector 사본은 C 폴더에 저장한다.
```yaml
projector_path: outputs/siglip2_base224_qwen3_17b/b/projector.pt
output_dir: outputs/siglip2_base224_qwen3_17b/c
```

**D / `d.yaml`** — **C의 결과가 아니라 B의 Projector**에서 독립적으로 출발한다.
```yaml
projector_path: outputs/siglip2_base224_qwen3_17b/b/projector.pt
output_dir: outputs/siglip2_base224_qwen3_17b/d
```

모델 이름과 설정 역시 **A/B/C/D 사이에서 의도대로 일치**하도록 맞춘다.

```yaml
vision_encoder:
  name: google/siglip2-base-patch16-224
  dtype: bfloat16
language_model:
  name: Qwen/Qwen3-1.7B
  dtype: bfloat16
data:
  batch_size: 2
  num_workers: 2
```

이것은 변경해야 할 일부 키를 보여주는 **발췌 예시**다. 학습용 YAML을 이 내용만으로 덮어쓰면 `train_path`, `val_path`, Optimizer, Scheduler, LoRA, System Prompt 등의 설정이 사라지므로 기존 전체 YAML을 유지하며 변경한다.

### 3.3. Notebook이 읽는 설정 파일 바꾸기

`notebooks/03_a_baseline.ipynb`, `03_b_alignment.ipynb`, `03_c_lora.ipynb`, `03_d_joint.ipynb`의 초기 코드 셀에는 다음 형식이 있다.

```python
CONFIG_FILE = "experiments/siglip2_base224_qwen3_17b/b.yaml"  # B 예시
with open(PROJECT_ROOT / "configs" / CONFIG_FILE, encoding="utf-8") as f:
    config = yaml.safe_load(f)
```

A, C, D는 마지막 파일명을 각각 `a.yaml`, `c.yaml`, `d.yaml`로 변경한다. **이 경로는 `configs/`를 기준으로 한 상대경로**다. Notebook을 실행하는 현재 작업 폴더를 기준으로 하는 것이 아니다.

**A의 예외:** 이전 버전의 A Notebook에서는 `save_evaluation(PROJECT_ROOT / "outputs/a_baseline", ...)`처럼 출력 위치가 하드코딩되어 있다. A 설정에 `output_dir`을 추가했다면 마지막 평가 저장 셀의 첫 번째 인자를 다음처럼 **실제로 변경해야 적용된다**.

```python
for path in save_evaluation(
    PROJECT_ROOT / config["output_dir"], val_result, config=config,
    dataset_path=PROJECT_ROOT / "data/vqa/val.jsonl", device=device,
    batch_size=data_config["batch_size"], elapsed_seconds=eval_seconds,
):
    print("Saved:", path)
```

원본 Notebook의 다른 줄이나 변수명은 해당 버전과 대조하여 유지한다.

---

## 4. 모델을 변경할 때 수정해야 할 코드

### 4.1. 같은 계열의 다른 버전

1. 먼저 YAML의 `vision_encoder.name` 또는 `language_model.name`을 바꾼다.
2. `src/models/vision_encoder.py`의 모델 로더가 해당 체크포인트를 정상적으로 처리하는지 확인한다.
3. `src/models/language_model.py`가 해당 LLM의 Hidden Size, Tokenizer, 프롬프트와 생성 방식을 처리하는지 확인한다.
4. Notebook에서 `Projector(input_dim=vision_encoder.hidden_size, output_dim=llm.hidden_size, ...)`처럼 모델 차원으로 생성되는지 확인한다.
5. 이미 다른 모델로 학습한 `projector.pt`를 **재사용하지 않는다**. 해당 조합에서 B를 새로 학습한다.

### 4.2. 다른 계열의 Vision Encoder — 코드 수정 필요

| 위치 | 확인·수정할 기능 |
|---|---|
| `src/models/vision_encoder.py` | 모델 및 이미지 프로세서 로딩, `forward()`, `hidden_size`, `num_tokens` |
| `src/data/preprocess.py` | 이미지 전처리, 이미지 토큰 자리 수, 입력 텐서 형식 |
| `src/models/vlm.py` | Vision 출력과 Projector 연결, 이미지 자리와 패치 토큰 수 일치 검사 |
| A/B/C/D Notebook | Encoder 클래스 구성, 설정 로딩, 최소 배치 테스트 |

CLIP·DINOv2의 출력은 **일관되게 `[batch, image_tokens, feature_dim]`** 형태로 맞추는 것을 권장한다. CLS 토큰 포함 여부, 마지막 층 특징 사용 여부 등을 실험 로그에 남긴다. 모델 ID만 교체해서 그대로 실행할 수 있다고 가정하지 않는다.

### 4.3. 다른 계열의 LLM — 코드 수정 필요

| 위치 | 확인·수정할 기능 |
|---|---|
| `src/models/language_model.py` | Tokenizer, Chat Template, System Prompt, 생성 옵션, 입력 임베딩 |
| `src/data/preprocess.py` | 이미지 자리 토큰과 질문·정답 포맷, Label 마스킹 |
| `src/models/vlm.py` | 이미지 임베딩과 텍스트 임베딩 합성, 자리 수 검사 |
| `src/models/lora.py` 또는 LoRA 생성 셀 | `q_proj`, `v_proj` 등 적용 대상 모듈의 실제 존재 여부 |

현 Qwen 계열은 `<|image_pad|>`를 이미지 자리 표시로 사용한다. 다른 LLM에 동일한 토큰이 기본으로 존재한다고 가정하지 않는다. **Tokenizer와 모델 임베딩 크기**, Special Token 처리, PEFT 호환성을 반드시 점검한다.

### 4.4. 구조를 바꿔도 결과 집계가 가능한 조건

학습 아키텍처는 달라도 `val_metrics.json`의 핵심 필드를 보존하면 자동 집계에 활용할 수 있다.

```json
{
  "metadata": {
    "vision_backbone": "모델 ID",
    "language_backbone": "모델 ID",
    "dataset_sha256": "평가 데이터의 해시",
    "samples": 3372
  },
  "metrics": {
    "micro_accuracy": 0.40,
    "macro_accuracy": 0.35,
    "by_type": {
      "count": {"accuracy": 0.49},
      "attribute": {"accuracy": 0.44},
      "spatial": {"accuracy": 0.39},
      "ocr": {"accuracy": 0.09}
    }
  }
}
```

위 JSON은 **필드 구조 예시**이며 수치는 임의의 예시다. 실제 평가에서는 `src/run_info.py`의 `save_evaluation()`을 활용하면 기존 평가·환경 정보 형식을 유지하기 쉽다.

---

## 5. A/B/C/D 실행 및 완료 확인

| 단계 | 학습되는 항목 | 시작점 | 기본 실행 Notebook | 완료 확인 |
|---|---|---|---|---|
| A — Baseline | 없음 | 무작위 Projector | `03_a_baseline.ipynb` | `val_metrics.json`, `val_predictions.jsonl` |
| B — Alignment | Projector | 새 Projector | `03_b_alignment.ipynb` | `projector.pt`, `run_info.json`, 평가 결과 |
| C — LoRA | LoRA만 | **B의 최적 Projector** | `03_c_lora.ipynb` | `adapter_model.safetensors`, Projector 사본, 평가 결과 |
| D — Joint | Projector + LoRA | **동일한 B의 최적 Projector** | `03_d_joint.ipynb` | D Projector, LoRA Adapter, 평가 결과 |

**추천 실행 흐름:** A(독립 평가) → B(학습·저장·평가) → C와 D(각각 B로부터 독립적으로 시작). C를 실행했다고 D가 C의 Adapter를 불러와야 하는 것은 아니다.

실행할 때는 각 Notebook의 커널과 설정 파일을 확인한 다음 위에서 아래로 실행한다. B·C·D는 학습 완료 뒤 모델 저장 셀과 평가 저장 셀까지 실행해야 한다. Hugging Face Hub 업로드는 선택 사항이며, 로컬 저장·평가가 완료되었다면 업로드 셀을 생략해도 된다.

**재현성 경고:** 벤치마크 셀에서 `trainer.train_step()`을 호출하면 실제로 가중치·Optimizer·Scheduler가 변경된다. 정식 학습 전에는 커널을 재시작하고 모델·Optimizer를 다시 초기화한다. Notebook을 수정한 경우 실행 출력에 남은 `Config: ...` 문구가 현재 코드와 일치하는지 확인한다.

### 실행 전 체크리스트

- [ ] 데이터·이미지 경로와 파일 수 확인
- [ ] A/B/C/D에 동일 모델 조합, 의도된 Seed·Prompt·평가 설정 적용
- [ ] 실험 ID 및 서로 다른 출력 폴더 지정
- [ ] C/D의 `projector_path`가 **같은 B 파일**을 가리키는지 확인
- [ ] GPU 메모리 여유와 Batch Size 확인
- [ ] Windows 절전·최대 절전 비활성화(장시간 실행 시)
- [ ] Notebook에서 Hugging Face 업로드 셀 실행 여부 결정

### 실행 후 체크리스트

- [ ] B의 Best Epoch·Best Validation Loss 기록 및 최적 가중치 저장 확인
- [ ] C/D의 LoRA Adapter와 Projector 저장 확인
- [ ] A/B/C/D 각각 `val_metrics.json` 생성 확인
- [ ] 동일 `dataset_sha256`, 평가 데이터 수, 생성·후처리·정규화 설정 확인
- [ ] GPU·학습 시간·결과 경고 확인

---

## 6. 저장 파일과 체크포인트의 의미

권장 출력 폴더 하나의 구성은 아래와 같다. A에는 학습 산출물인 `run_info.json`, `config.yaml`, 체크포인트가 기본적으로 없다.

```text
outputs/<실험ID>/
├── a/
│   ├── val_metrics.json
│   └── val_predictions.jsonl
├── b/
│   ├── projector.pt
│   ├── config.yaml
│   ├── run_info.json
│   ├── val_metrics.json
│   └── val_predictions.jsonl
├── c/
│   ├── projector.pt                 # B Projector의 저장 사본
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── config.yaml
│   ├── run_info.json
│   ├── val_metrics.json
│   └── val_predictions.jsonl
└── d/
    ├── projector.pt                 # D에서 추가 학습된 Projector
    ├── adapter_config.json
    ├── adapter_model.safetensors
    ├── config.yaml
    ├── run_info.json
    ├── val_metrics.json
    └── val_predictions.jsonl
```

| 파일 | 의미 | 공유 우선순위 |
|---|---|---|
| `config.yaml` | **실행 당시** 설정 사본. 원본 `configs/*.yaml`과 달라졌을 수 있음 | 높음 |
| `run_info.json` | 학습 이력, 설정, 파라미터 수·시간·환경 중 코드가 실제로 기록한 값 | 높음 |
| `val_metrics.json` | 정확도, 평가 데이터 해시·샘플 수, 생성·후처리 조건 | **필수** |
| `val_predictions.jsonl` | 문항별 원본 응답·정답 여부 등 오답 분석용 기록 | 권장(배포 조건 확인) |
| `projector.pt` | B/C/D의 Projector 가중치. **B, C, D에서 의미가 다름** | 재사용할 때 필요 |
| `adapter_model.safetensors`, `adapter_config.json` | C/D LoRA 복원에 필요한 파일 | 재사용할 때 필요 |

`checkpoints/`에 이미 존재하던 팀 원본 가중치와 `results/` 루트의 기존 평가 파일은 **이번 경량 실행 결과와 다른 출처**일 수 있다. 모델·실험 ID를 확인하기 전에는 섞거나 덮어쓰지 않는다. 모델 원본 가중치(Hugging Face Base 모델)는 위 저장 파일에 포함되지 않는다.

---

## 7. 결과 자동 집계 — `aggregate_result.py`

집계 스크립트는 학습하지 않으며 GPU가 필요하지 않다. 기존 JSON/YAML의 평가·학습 메타데이터를 읽는다. `projector.pt`와 LoRA Adapter, 대용량 `val_predictions.jsonl`의 실제 내용은 분석하지 않는다(존재 여부만 확인할 수 있음).

### 7.1. 모든 실험 자동 탐색

```powershell
cd D:\vlmproject
.\.venv\Scripts\python.exe scripts\aggregate_result.py --all
```

기존 **평면형**(`outputs/b_alignment_local/`, `outputs/c_lora_smoke/` 등)과 권장 **계층형**(`outputs/<실험ID>/a/`, `b/`, `c/`, `d/`)을 인식한다. 자동 탐색은 **`val_metrics.json`이 존재하는 폴더만** 집계한다. 알 수 없는 임의 폴더 이름의 실험 단계까지 추측하는 기능은 아니다.

생성 파일 예시:

```text
results/experiments/
├── all_experiments.csv
├── all_experiments.json
├── local/
│   ├── summary.csv
│   └── summary.json
├── smoke/
│   ├── summary.csv
│   └── summary.json
└── <실험ID>/
    ├── summary.csv
    └── summary.json
```

`summary.csv`는 표·그래프용, `summary.json`은 원본 메타데이터와 경고를 포함한 상세 기록용이다. CSV는 Excel에서 한글이 읽히도록 UTF-8 BOM으로 저장한다.

### 7.2. 특정 실험만 수동 집계

```powershell
.\.venv\Scripts\python.exe scripts\aggregate_result.py `
  --a outputs/clip_qwen17b/a `
  --b outputs/clip_qwen17b/b `
  --c outputs/clip_qwen17b/c `
  --d outputs/clip_qwen17b/d `
  --output-dir results/experiments/clip_qwen17b
```

`--output-dir`는 **선택 옵션**이다. 지정하지 않으면 기본 출력 위치가 사용된다. `--all`과 수동 `--a`~`--d`는 함께 사용할 수 없다. 경고가 있을 때 종료 코드 1을 받으려면 `--strict`를 추가한다. 단, **일부 단계 누락도 경고**로 처리될 수 있어 Smoke처럼 일부 단계만 수행한 실험에서 `--strict`가 실패할 수 있다.

### 7.3. 반드시 확인할 집계 항목

| 분류 | 확인 항목 |
|---|---|
| 모델 | Vision Encoder, LLM, 학습 방식(A/B/C/D), 모델 조합 ID |
| 데이터 | 평가 파일명, 샘플 수, `dataset_sha256` |
| 성능 | Micro/Macro Accuracy, Count/Attribute/Spatial/OCR 유형별 정확도 |
| 학습 | 설정 Epoch, 완료 Epoch, Best Epoch, Loss, 학습률·LoRA·Seed(저장 설정 확인) |
| 비용 | GPU 이름, 학습·평가 시간, VRAM(실제 저장한 경우) |
| 재현성 | 설정 사본, 해당 코드의 Git Commit, 체크포인트 경로 |

**누락된 항목은 0으로 간주하지 않는다.** 현재 집계 스크립트의 특정 필드명이 실제 `run_info.json` 키와 일치하지 않으면 CSV가 빈 값일 수 있으니 `summary.json`의 원본 기록도 확인한다. `--all` 성공은 **자동 수집 성공**이지 서로 다른 모델의 공정한 비교를 보증하지 않는다.

### 7.4. 실제 실행에서 본 경고 예시

- `local: 공통 A 결과 ... 연결` → A가 별도 `outputs/a_baseline`에 있었으나 모델·평가 조건 일치를 확인해 Local에 연결했다는 안내.
- `smoke: A 결과 없음` → Smoke는 B/C/D만 실행했으므로 부분 실험 안내. 정상일 수 있다.
- **Smoke의 4문항 정확도는 3,372문항 전체 검증의 성능 순위에 넣지 않는다.**

---

## 8. 완료된 경량 모델 실험 사례

**실험 조합:** `google/siglip2-base-patch16-224` + `Qwen/Qwen3-1.7B`  
**데이터:** Train 54,726건, Validation 3,372건  
**환경:** RTX 4070 SUPER, BF16, 실측 실행 설정 Batch Size 2 / Worker 2  
**방법:** A 미학습 / B 최대 3 Epoch / C 1 Epoch / D 1 Epoch

| 실험 | Micro Accuracy | Macro Accuracy | 비고 |
|---|---:|---:|---|
| A | 12.04% | 10.28% | 무작위 Projector |
| B | 40.30% | 35.28% | Best Epoch 2, Best Val Loss 약 1.1711 |
| C | 42.20% | 37.09% | B Projector 고정 + LoRA |
| D | **43.56%** | **38.39%** | B Projector + LoRA 공동 학습 |

이 결과는 **하나의 경량 조합에서 수행한 검증 사례**이며 다른 팀원이 반드시 달성해야 하는 목표 정확도가 아니다. B의 기록상 소요 시간에는 Windows 절전으로 인한 장시간 중단이 포함된다. 모델 간 시간 비교 시 단순한 총 경과 시간을 그대로 사용하지 않는다. OCR 정확도는 다른 유형보다 낮아 별도 분석의 가치가 있다.

---

## 9. GitHub에 공유하는 방법

### 9.1. 권장 업로드 대상

- **우선 공유:** 새 실험 YAML, 변경된 Notebook/모델 어댑터 코드, `scripts/aggregate_result.py`, 이 README, 실험별 `val_metrics.json` 및 `run_info.json`, 통합 `summary.csv/json`.
- **필요에 따라 공유:** `val_predictions.jsonl`(데이터 이용·배포 조건 확인), `projector.pt`, LoRA Adapter 및 복원 설정.
- **일반적으로 제외:** `data/` 원본 이미지, `.venv/`, Hugging Face 캐시, 토큰·비밀번호·`.env`, 불필요한 대형 실행 로그.

GitHub 일반 Git에서는 개별 파일이 100MiB를 넘으면 일반 푸시가 차단된다. 모델 가중치가 커지면 Git LFS나 팀에서 정한 별도 저장소를 사용한다. 현재 체크포인트 파일이 작더라도 모든 실험의 가중치를 무제한으로 커밋하지 않는다.

기존 `.gitignore`에 `results/`, `outputs/`, `*.pt`, `*.safetensors` 등이 포함되어 있을 수 있다. **Git이 결과를 자동으로 추적할 것이라고 가정하지 않는다.** 또한 `results/`에 원본 팀 실험 파일이 있어 이번 실험과 구별해야 한다.

### 9.2. 안전한 작업 절차

```powershell
cd D:\vlmproject
git status --short
git switch -c feature/training-guide

# 아래는 예시. 실제 파일이 존재하며 공유 대상임을 확인한 뒤 추가한다.
git add README_TRAINING.md scripts/aggregate_result.py
git add configs/experiments/

git status --short
git diff --cached --stat
# 변경사항 확인 후 커밋
git commit -m "docs: add VLM training guide and experiment aggregation"
```

`results/`가 Git에서 무시된다면 **공유할 요약 파일을 추적 가능한 별도 폴더로 복사**하거나, 팀 정책에 따라 선택한 파일만 `git add -f <경로>`로 추가한다. 원본 저장소의 `.gitignore`를 일괄 삭제하지 않는다. 현재 작업 중인 브랜치와 팀원의 변경 사항을 먼저 확인하고 Pull Request로 병합한다.

---

## 10. 문제 해결·주의사항

| 증상·상황 | 확인할 내용 |
|---|---|
| `FileNotFoundError` 설정 YAML | Notebook의 `CONFIG_FILE`은 `configs/` 기준 상대경로인가? 파일을 옮기고 코드만 옛 경로로 남기지 않았는가? |
| C/D에서 B Projector를 찾지 못함 | C/D의 `projector_path`가 같은 조합의 B `projector.pt`를 가리키는가? B의 저장 셀까지 실행했는가? |
| Projector `load_state_dict` 차원 오류 | Vision/LLM Hidden Size나 Projector 구조가 바뀌었는가? 다른 모델의 B 체크포인트를 혼용했는가? |
| 이미지 토큰 수 불일치 | Encoder의 실제 패치 토큰 수와 Preprocessor가 확장한 이미지 자리 수가 같은가? |
| CUDA OOM | Batch Size 1 시험, 모델 크기·이미지 토큰 수·Precision·Activation 확인. Worker 변경만으로 VRAM 부족을 해결할 수 없음 |
| Windows Notebook에서 Worker 오류 | `num_workers=0`으로 재현하고, 필요시 `.py` 실행과 `if __name__ == "__main__":` 구조 검토 |
| 학습 시간 급증 | 절전/최대 절전 여부, GPU 부하·공유 GPU 메모리 및 디스크 I/O 확인. `it/s`와 `s/it`를 혼동하지 않기 |
| Eval 파일이 없는데 학습 완료 | Notebook의 저장·평가 셀 실행 여부 확인. 학습 완료와 평가 완료는 다름 |
| `--all`에서 새 실험을 찾지 못함 | 폴더 규칙이 평면형/계층형에 맞는가? 각 단계 폴더에 `val_metrics.json`이 있는가? |
| 집계 결과의 VRAM·파라미터 수가 비어 있음 | 원본 기록이 없거나 JSON 필드 이름이 다를 수 있음. 0으로 채우지 말고 원본 `run_info.json` 확인 |
| 정확도 비교가 이상함 | 데이터 해시, 샘플 수, 답변 후처리, 생성 옵션, 평가 대상 분할 확인 |

**마지막 원칙:** 모델 변경 → 새 실험 ID → 독립 설정·체크포인트 → 동일 기준 평가 → 결과 자동 집계 → 재현 정보와 함께 공유. 이 과정을 지키면 모델 구조가 달라도 동일한 결과 형식을 통해 비교를 이어갈 수 있다.
