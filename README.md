# computer_vision_vlm

텍스트 전용 LLM(Qwen3-4B)과 동결된 비전 인코더(SigLIP2)를, 직접 설계한 2층 MLP Projector로 연결해 VQA(이미지 질의응답)를 수행하는 VLM 프로젝트다. 비전 인코더와 LLM 원본은 동결하고, Projector와 LoRA만 학습한다.

```
이미지 ──▶ SigLIP2 (동결) ──▶ Projector (학습) ──┐
                                                 ├──▶ 임베딩 병합 ──▶ Qwen3-4B (동결 / LoRA) ──▶ 답변
질문 ────▶ 채팅 템플릿 ──▶ 토큰화 ──▶ 임베딩 ───┘
```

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

전체 흐름을 간단히 쓰면 다음과 같다.

```text
원본 데이터 → Dataset + Preprocessor → Collator → 배치 → VLM → 답변 디코딩
```

| 구성 | 내용 |
|---|---|
| 비전 인코더 | `google/siglip2-so400m-patch16-512` (동결, 512px, 이미지 토큰 1,024개 × 1152차원) |
| LLM | `Qwen/Qwen3-4B` (동결, hidden 2560, thinking 끔) |
| Projector | 2층 MLP 1152 → 2560 → 2560 (GELU), 9,507,840개, 직접 구현 |
| LoRA | q_proj, v_proj / r 8 / alpha 16, 2,949,120개 (실험 C, D) |
| 데이터 | GQA, VQAv2, TallyQA, TextVQA, CLEVR에서 고른 4개 유형(수량, 속성, 공간, 문자). train 54,726 / val 3,372 / test 1,800문항 |
| 평가 | 유형별 Accuracy, 수량 MAE, 문자 EM·CER. 대표 지표는 유형별 정확도 평균(Macro) |

과제 규칙에 따라 사전학습된 VLM, 사전학습된 Projector·멀티모달 LoRA 가중치, 외부 VLM API는 사용하지 않는다.

## 결과 요약

검증셋(`val.jsonl`, 3,372문항) 기준이다. 정규화(유니코드·대소문자·공백) 후 정답과 완전히 같아야 정답으로 친다. 채점 기준은 [5절](#5-평가-방법)에 있다.

| 실험 | 수량 | 속성 | 공간 | 문자 (EM) | **Macro** | Micro |
|---|---|---|---|---|---|---|
| A: 랜덤 Projector | 15.92% | 14.90% | 7.50% | 2.01% | **10.08%** | 11.95% |
| B: Projector 학습 | 61.60% | 69.46% | 61.75% | 41.60% | **58.60%** | 61.77% |
| C: B 고정 + LoRA | 62.51% | 73.18% | 63.13% | 43.11% | **60.48%** | 63.76% |
| **D: Projector + LoRA (최종)** | **63.79%** | **73.74%** | **68.00%** | **48.62%** | **63.54%** | **66.16%** |

| 실험 | 수량 MAE | 문자 CER | best epoch | train loss | val loss |
|---|---|---|---|---|---|
| B | 1.01 | 0.557 | 2 / 3 | 0.9397 | 0.7017 |
| C | 0.99 | 0.556 | 1 / 1 | 0.5491 | 0.7257 |
| D | 0.96 | 0.509 | 1 / 1 | 0.5810 | **0.6840** |

D가 네 유형과 모든 보조 지표에서 가장 좋아 최종 모델로 정했다.

- **B:** 3 epoch 중 val loss가 가장 낮은 epoch 2 가중치를 썼다. epoch 3에서는 train loss가 내려가고 val loss가 올라갔다(과적합).

  | epoch | train loss | val loss |
  |---|---|---|
  | 1 | 1.4673 | 1.0535 |
  | 2 | 0.9397 | **0.7017** |
  | 3 | 0.5500 | 0.7271 |

- **B → C:** C가 Macro 1.9%p, Micro 2.0%p 높다. 같은 문항에서 B만 맞힌 문항은 139개, C만 맞힌 문항은 206개다(McNemar 검정 p < 0.001). 향상은 대부분 속성 유형(+3.7%p, p < 0.001)에서 나왔고, 수량·공간·문자도 올랐지만 유형별로는 유의하지 않다(p 0.29~0.41).
- **val loss와 정확도가 반대로 움직였다:** C의 val loss(0.7257)는 B(0.7017)보다 높지만 정확도는 더 높다. val loss는 정답 토큰에 준 확률의 평균이고, 정확도는 가장 확률이 높은 답이 맞는지만 본다. LoRA가 맞히는 문항은 늘렸지만 틀리는 문항에서 더 확신 있게 틀린 것으로 보인다. 그래서 최종 모델은 val loss가 아니라 생성 정확도로 고른다.
- **C → D:** C와 D는 Projector 학습 여부만 다르다. D가 Macro 3.1%p, Micro 2.4%p 높고, 전체로 81문항을 더 맞혔다(2,150 → 2,231). 향상은 공간(+4.9%p)과 문자(+5.5%p, CER 0.556 → 0.509)에서 컸고, 수량(+1.3%p)과 속성(+0.6%p)은 조금 올랐다. LoRA만 학습한 C는 주로 속성을 올렸던 것과 달리, Projector를 함께 학습하면 위치와 글자처럼 세밀한 이미지 정보를 LLM에 더 잘 전달한다.
- **D는 val loss와 정확도가 함께 좋아졌다:** D의 train loss(0.5810)는 C(0.5491)보다 높지만 val loss(0.6840)는 B·C보다 낮다. 학습 데이터에 덜 맞추면서 처음 보는 데이터에는 더 잘 일반화했다. 학습이 끝난 D의 Projector는 B에서 층별로 13~21% 바뀌었다(상대 변화량).
- **학습 환경:** NVIDIA A40 48GB 1장. B는 epoch당 약 8.9시간(검증 포함), 최대 GPU 메모리 24.6GB가 들었다. C는 1 epoch에 9시간 31분, 26.6GB, D는 9시간 36분, 26.7GB가 들었다. 검증 생성 평가는 B 약 11분, C 약 12.5분이 걸렸다.

## 목차

1. [빠른 시작](#1-빠른-시작)
2. [실험 구성](#2-실험-구성)
3. [프로젝트 구조](#3-프로젝트-구조)
4. [데이터](#4-데이터)
5. [평가 방법](#5-평가-방법)
6. [전처리: VQAPreprocessor](#6-전처리-vqapreprocessor)
7. [Dataset과 Collator](#7-dataset과-collator)
8. [모델 구성](#8-모델-구성)
9. [VLM 실행 과정](#9-vlm-실행-과정)
10. [학습 루프: Trainer](#10-학습-루프-trainer)
11. [검증 방법](#11-검증-방법)
12. [비전 인코더 교체](#12-비전-인코더-교체)
13. [남은 작업](#13-남은-작업)

---

## 1. 빠른 시작

### 1-1. 설치

Python 3.11과 [uv](https://docs.astral.sh/uv/)를 사용한다.

```bash
git clone https://github.com/computer-vision-vlm/vlm_project.git
```

```bash
cd vlm_project && uv sync
```

모델 가중치는 처음 실행할 때 Hugging Face 캐시(`~/.cache/huggingface/hub`)로 받는다. 용량이 커서(합계 약 10GB) 미리 받아 두는 편이 편하다.

```bash
uv run hf download google/siglip2-so400m-patch16-512
```

```bash
uv run hf download Qwen/Qwen3-4B
```

### 1-2. 데이터 생성

데이터(`data/vqa/`)는 git에 없다. 스크립트 한 줄로 만들며, 기본 인자로 빈 폴더에 실행하면 모두 같은 데이터가 나온다. 자세한 내용은 [4절](#4-데이터)에 있다.

```bash
uv run --with pyarrow python scripts/download_data.py
```

위 명령은 D+용 `train_plus.jsonl`도 생성한다. 기존 D용 데이터가 이미 준비된 폴더에서는 아래 명령으로 추가 20,000문항만 구성할 수 있다.

```bash
uv run --with pyarrow python scripts/download_data.py --steps plus --overwrite
```

### 1-3. 실험 실행

학습과 평가는 노트북으로 한다. 각 노트북을 개별 커널에서 위에서 아래로 실행한다. C와 D는 B가 저장한 `outputs/b_alignment/projector.pt`에서 시작하므로 **B를 먼저** 실행해야 한다.

| 순서 | 노트북 | 하는 일 |
|---|---|---|
| 1 | `notebooks/03_a_baseline.ipynb` | 랜덤 Projector로 검증 평가 (학습 없음) |
| 2 | `notebooks/03_b_alignment.ipynb` | Projector 학습 → 저장 → 검증 평가 → Hub 업로드 |
| 3 | `notebooks/03_c_lora.ipynb` | B Projector 고정, LoRA 학습 → 저장 → 평가 → 업로드 |
| 3 | `notebooks/03_d_joint.ipynb` | B Projector에서 시작해 Projector와 LoRA 함께 학습 → 저장 → 평가 → 업로드 |
| 4 | `notebooks/03_d_plus.ipynb` | D와 같은 과정을 `d_plus.yaml`로 실행. 데이터만 `train_plus.jsonl`로 바뀌고, 학습 전에 모든 이미지 파일이 있는지 확인한다 |
| 5 | `notebooks/03_e_lora_all.ipynb` | D+ 결과(`outputs/d_plus`)에서 이어 학습. D+ adapter를 LLM에 합친 뒤 모든 선형층 LoRA(r 16)를 붙여 Projector와 함께 학습한다. 먼저 `scripts/make_e_split.py`로 `train_e.jsonl`을 만든다 |

Qwen3-4B 학습은 A40(48GB)에서 batch 2로 했다(최대 할당 메모리 24.6GB). 로컬(Apple Silicon 등)에서는 전체 학습이 어렵다. 설정의 모델 이름을 `Qwen/Qwen3-0.6B`, dtype을 `float32`로 바꾸고 샘플 몇 개로 동작만 확인한다.

### 1-4. GPU 서버에서 백그라운드로 실행

SSH 연결이 끊겨도 계속 돌도록 `tmux` 안에서 [papermill](https://papermill.readthedocs.io/)로 실행한다. papermill은 노트북의 모든 셀을 순서대로 실행하고, 출력이 담긴 사본을 `runs/`에 저장한다. 원본 노트북은 바뀌지 않는다.

```bash
uv run python -m ipykernel install --user --name vlm
```

```bash
mkdir -p runs logs && for nb in 03_a_baseline 03_b_alignment 03_c_lora 03_d_joint 03_d_plus; do uv run --with papermill papermill notebooks/$nb.ipynb runs/$nb.ipynb -k vlm --log-output > logs/$nb.log 2>&1 || break; done
```

- 진행 상황은 `tail -c 400 logs/03_b_alignment.log`로 본다. 진행 표시줄이 한 줄을 덮어쓰므로 `tail -n`보다 이 방식이 읽기 편하다.
- epoch 결과와 정확도만 보려면 `grep -a "Epoch [0-9] |\|복원\|정확도" logs/03_b_alignment.log`를 쓴다.
- RunPod에서 Pod를 멈추면(stop) GPU 할당이 풀려, 다시 켤 때 그 GPU를 다른 사용자가 쓰고 있을 수 있다. 이때 마이그레이션하면 Pod 디스크의 데이터가 옮겨지지 않을 수 있으므로, 실험이 이어지는 동안에는 Pod를 켜 둔다.

### 1-5. 결과 파일과 Hub 업로드

각 노트북은 `outputs/<실험>/`에 다음 파일을 저장한다. `outputs/`는 git에 올리지 않는다.

| 파일 | 내용 | 실험 |
|---|---|---|
| `projector.pt` | Projector 가중치와 설정 (`projector_state_dict`, `config`) | B, C, D |
| `adapter_config.json`, `adapter_model.safetensors` | PEFT LoRA adapter | C, D |
| `config.yaml` | 실험에 쓴 설정 전체 | B, C, D |
| `run_info.json` | 파라미터 수, 데이터 수, loss 기록, 학습 시간, GPU 환경 (보고서용) | B, C, D |
| `val_predictions.jsonl` | 검증 문항별 원본 출력, 최종 답변, 정답 여부 | A~D |
| `val_metrics.json` | 유형별 지표와 평가 조건(데이터 sha256, 생성 설정, 환경) | A~D |

LLM과 비전 인코더 원본 가중치는 저장하지 않는다. 마지막 업로드 셀은 위 파일을 비공개 Hub 저장소(`<사용자명>/<설정의 hub_repo>`)에 올린다. 먼저 터미널에서 `hf auth login`으로 로그인하고, 토큰은 코드나 파일에 넣지 않는다.

## 2. 실험 구성

| 실험 | Projector | LoRA | lr / epoch | 학습 파라미터 | 설정 | 출력 폴더 / Hub 저장소 |
|---|---|---|---|---|---|---|
| A | 랜덤 초기화 (seed 0), 학습 안 함 | 없음 | - | 0 | `configs/a_baseline.yaml` | `outputs/a_baseline` / 업로드 안 함 |
| B | 학습 | 없음 | 1e-4 / 3 (best 복원) | 9,507,840 | `configs/b_alignment.yaml` | `outputs/b_alignment` / `vlm-b-alignment` |
| C | B 가중치 로드 후 고정 | q_proj, v_proj / r 8 / alpha 16 | 5e-5 / 1 | 2,949,120 | `configs/c_lora.yaml` | `outputs/c_lora` / `vlm-c-lora` |
| D | B 가중치에서 시작해 함께 학습 | q_proj, v_proj / r 8 / alpha 16 | 5e-5 / 1 | 12,456,960 | `configs/d_joint.yaml` | `outputs/d_joint` / `vlm-d-joint` |
| D+ | D와 동일 (데이터만 `train_plus.jsonl`) | q_proj, v_proj / r 8 / alpha 16 | 5e-5 / 1 | 12,456,960 | `configs/d_plus.yaml` | `outputs/d_plus` / `vlm-d-plus` |
| E | D+ Projector에서 이어 학습 (D+ adapter는 LLM에 병합) | 모든 선형층 7종 / r 16 / alpha 32 | 5e-5 / 1 | 42,537,984 | `configs/e_lora_all.yaml` | `outputs/e_lora_all` / `vlm-e-lora-all` |

- **비교 설계:** A→B는 Projector 정렬의 효과, B→C는 LoRA의 효과를 본다. C와 D는 lr, epoch, LoRA 설정, 데이터가 같고 Projector 학습 여부만 다르므로, C→D는 Projector 추가 학습의 효과다.
- **D+ (최종 제출 모델):** A~D는 같은 train으로 비교하고, D+만 실사 공간·OCR 문항을 보강한 train으로 학습한다. D와 데이터 외 조건(B Projector 시작점, lr, epoch, LoRA, val)이 같으므로 D→D+는 데이터 보강의 효과다. A~D 비교표에는 넣지 않고 따로 보고한다.
- **E (최종 모델 후보):** D+ 검증과 실사진 150문항 테스트에서 오답의 절반이 공간·관계 추론이어서, LLM 쪽 학습 범위를 q·v에서 모든 선형층(q, k, v, o, gate, up, down)으로 넓힌다. D+ 가중치에서 이어 학습하므로 새 이미지는 받지 않고 `train_plus.jsonl`에서 30,000문항을 다시 뽑는다. 이때 D+에서 생긴 큰 수 쏠림(정답 0~4를 5 이상으로 답함)을 줄이려고 정답이 5 이상인 실사진 수량 문항은 600개(실사진 수량의 12.7%, val은 11.4%)로 제한한다. LoRA 범위와 데이터 구성이 함께 바뀌므로 개별 효과 비교가 아니라 최종 모델 후보로 보고한다. 추론할 때는 원본 LLM에 `base_adapter/`(D+ adapter)를 합친 뒤 E adapter를 적용한다.
- **C·D의 lr과 epoch:** B가 epoch 3에서 과적합됐다(train loss는 내려가고 val loss는 올라감). LoRA는 Projector보다 학습 데이터를 더 빨리 외울 수 있으므로, C·D는 B의 절반 lr로 1 epoch만 학습한다.
- **모든 실험 공통:** batch 2, AdamW(weight decay 0), warmup 5% + cosine 스케줄, gradient clipping 1.0, seed 0. early stopping은 patience 1, min_delta 0.001이다. 생성은 greedy(`do_sample=False`, `num_beams=1`), `max_new_tokens` 32, 왼쪽 패딩, thinking 끔이다.
- **설정 파일 규칙:** `vision_encoder`와 `language_model` 절은 A~D 모두 같아야 한다. C·D 노트북은 B의 `projector.pt`에 저장된 설정과 비교해 다르면 멈춘다.
- **학습 데이터 경로**는 설정의 `data.train_path`, `data.val_path`에서 읽는다.

## 3. 프로젝트 구조

```
vlm_project/
├── configs/
│   ├── a_baseline.yaml        # 실험 A: 모델 이름, dtype, 시스템 프롬프트, 생성 길이
│   ├── b_alignment.yaml       # 실험 B: + 데이터 경로, optimizer, scheduler, early stopping, Hub 저장소
│   ├── c_lora.yaml            # 실험 C: + B Projector 경로, LoRA 설정
│   ├── d_joint.yaml           # 실험 D: C와 같고 출력 폴더·저장소만 다름
│   ├── d_plus.yaml            # 실험 D+: D와 같고 train 경로·출력 폴더·저장소만 다름
│   └── e_lora_all.yaml        # 실험 E: D+에서 이어 학습, 모든 선형층 LoRA r 16
├── scripts/
│   ├── download_train.py      # train 분할 다운로드
│   ├── download_val.py        # val 분할 다운로드
│   ├── download_data.py       # 공통 수집 로직과 전체 데이터 구성
│   ├── vqa_rules.py           # 문항 선별과 이미지 ID 기반 분할
│   ├── vqa_images.py          # 이미지 저장과 유사 이미지 검사
│   ├── vqa_sources/           # 출처별 리더(gqa, vqav2, tallyqa, textvqa, clevr)와 D+ 수량 문항 수집(count_train)
│   ├── dplus.py               # D+용 추가 20,000문항 선별 (download_data.py의 plus 단계)
│   ├── audit_dplus.py         # 저장된 D+ 이미지의 일치·유사 쌍 재검사
│   └── make_e_split.py        # 실험 E용 train_e.jsonl (train_plus에서 30,000문항)
├── src/
│   ├── data/
│   │   ├── preprocess.py      # VQAPreprocessor: 이미지·텍스트 → 텐서 (프롬프트 규칙 전부)
│   │   ├── dataset.py         # VQADataset: JSONL 한 줄 → 샘플
│   │   ├── collator.py        # VQACollator: 샘플 목록 → 배치 (패딩 방향 지정)
│   │   └── postprocess.py     # 생성 결과에서 </think> 뒤 최종 답변만 분리
│   ├── models/
│   │   ├── vision_encoder.py  # SigLIP2 비전 타워 (동결)
│   │   ├── projector.py       # 2층 MLP (학습)
│   │   ├── language_model.py  # Qwen3 (동결, LoRA는 노트북에서 부착)
│   │   └── vlm.py             # 세 모듈 결합, 이미지 자리에 임베딩 병합
│   ├── engine/
│   │   ├── trainer.py         # 학습 루프: 토큰 가중 loss, early stopping, best epoch 복원
│   │   └── predictor.py       # 배치 생성과 채점
│   ├── metrics.py             # 정규화, 유형별 지표 (Accuracy, MAE, EM, CER)
│   ├── run_info.py            # 보고서용 실험 기록, 검증 결과 저장
│   └── utils.py               # get_device (cuda → mps → cpu)
├── notebooks/
│   ├── 00_preprocess.ipynb        # 전처리 단계별 확인 (프롬프트, 자리 확장, 정답 토큰)
│   ├── 01_vision_encoder.ipynb    # 인코더 출력 모양, 동결 확인
│   ├── 02_language_model.ipynb    # 텍스트 전용 생성 (초기 버전, 참고용)
│   ├── 03_vlm.ipynb               # 전처리 → DataLoader → VLM 생성 확인
│   ├── 03_a_baseline.ipynb        # 실험 A
│   ├── 03_b_alignment.ipynb       # 실험 B
│   ├── 03_c_lora.ipynb            # 실험 C
│   ├── 03_d_joint.ipynb           # 실험 D
│   ├── 03_d_plus.ipynb            # 실험 D+ (D + 보강 데이터)
│   └── 03_e_lora_all.ipynb        # 실험 E (D+에서 이어 학습, 모든 선형층 LoRA)
├── data/vqa/                      # (git 제외) 1-2의 스크립트로 생성
└── outputs/                       # (git 제외) 노트북이 저장하는 실험 결과
```

`main.py`는 IDE가 만든 기본 파일로, 프로젝트에서 쓰지 않는다.

## 4. 데이터

프로젝트 루트에서 통합 명령을 실행하면 기존 실험의 학습 54,726문항(기본 32,726 + 보강 22,000), 검증 3,372문항, 테스트 1,800문항을 구성한다. 기본 출력 폴더는 `data/vqa/`다.

학습 데이터를 생성할 때 D+용 `train_plus.jsonl`도 저장한다. 기존 학습 54,726문항에 GQA 개방형 8,000문항, TextVQA OCR 8,000문항, 정답이 5 이상인 수량 4,000문항을 더해 **74,726문항**을 구성한다. 검증과 테스트는 D와 공유한다. 기존 54,726문항과 평가 파일이 있으면 `--steps plus`로 D+만 만들 수 있다.

```bash
uv run --with pyarrow python scripts/download_data.py
```

각 Hugging Face 저장소의 리더는 `scripts/vqa_sources/` 아래에 있다. `gqa.py`, `vqav2.py`, `tallyqa.py`, `textvqa.py`, `clevr.py`가 각각 원본 필드, shard, 분할 및 최종 학습 목표(`TRAIN_TARGETS`)를 정의한다. 데이터 다운로드 명령 하나로 최종 문항까지 수집한다. 검증·테스트 이미지를 먼저 확보한 뒤 같은 이미지 ID와 유사 이미지 해시를 검사하면서 목표를 채운다.

학습 코드는 통합 `data/vqa/train.jsonl`을 읽는다. 동시에 `data/vqa/by_source/<출처>/{train,val,test}.jsonl`에 해당 출처의 행을 같은 순서로 저장한다. 이미지 경로는 통합 파일과 동일하게 `data/vqa/` 기준이다. 개별 분할을 실행하면 요청한 분할 파일만 갱신한다. D+용 `train_plus.jsonl`도 같은 방식으로 출처별로 저장한다.

| 실행 명령 (아래 파일명 앞에 `uv run --with pyarrow python scripts/`를 붙인다) | 결과 |
|---|---|
| `download_data.py --steps train` | 보강을 포함한 train과 중복 제거한 val |
| `download_train.py` | 보강을 포함한 train. 누수 검사용 val/test는 임시 폴더에서 구성한다 |
| `download_val.py` | val만 내려받는다 |
| `download_data.py --steps dedup` | 개별 다운로드 후 val에서 train과 중복된 이미지를 제거한다 |
| `download_data.py --steps test` | 저장된 train/val을 기준으로 test를 선별한다 |

개별 다운로드에는 같은 출처·shard 범위와 `--val-ratio`를 사용한다. 학습 다운로드는 통합 실행과 같은 시드와 선별 순서를 사용한다. val 단독 다운로드는 독립 시드로 시작하므로 일부 검증 문항이나 행 순서가 달라질 수 있다. 기존 실험을 재현할 때는 빈 출력 폴더에 통합 명령을 실행한다.

| 출처 | 유형 | 선별 규칙 | train / val | test |
|---|---|---|---|---|
| GQA | attribute, spatial | `semantic=attr` → 속성, `semantic=rel` + 공간어(left/right/behind…) → 공간 | 프로젝트 매핑: 원본 val_balanced 이미지 shard 0~2 → train, testdev → val | val_balanced 중 train에 안 쓰인 이미지 |
| VQAv2 | count, attribute | `how many` + 숫자 답 → 수량, `what color` → 속성 | validation shard 0~9, 이미지 id 해시 9:1 | validation shard 10, 11 |
| TallyQA | count | 전부 counting | test shard 0~1, 이미지 해시 9:1 | test shard 2 |
| TextVQA | ocr | 10명 응답의 최빈값을 정답으로 | 공식: train shard 0~3 → train, validation shard 0 → val | validation shard 1 |
| CLEVR | count, attribute, spatial | `question_type`으로 분류 | val shard 0~1, 이미지 해시 9:1 | val shard 2 |

기본 설정에서 출처별로 생성하는 최종 train 문항 수는 다음과 같다.

| 출처 | 수량 | 속성 | 공간 | 문자 | 합계 |
|---|---:|---:|---:|---:|---:|
| GQA | 0 | 7,000 | 8,000 | 0 | 15,000 |
| VQAv2 | 5,031 | 5,712 | 0 | 0 | 10,743 |
| TallyQA | 6,000 | 0 | 0 | 0 | 6,000 |
| TextVQA | 0 | 0 | 0 | 10,000 | 10,000 |
| CLEVR | 5,000 | 3,202 | 4,781 | 0 | 12,983 |
| 합계 | 16,031 | 15,914 | 12,781 | 10,000 | 54,726 |

- 이미지 수는 train 28,379장(기본 12,704장 + 보강 15,675장), val 1,283장, test 1,800장이다. 보강은 문항보다 서로 다른 이미지를 늘리는 것이 목적이라 이미지당 문항 수를 1~2개로 제한했다.
- 보강 시 val/test와 내용 해시로 같은 사진이라 뺀 이미지가 60장이다. 추가분과 val·test 사이에 같은 이미지 id나 바이트가 같은 파일은 없다.
- test를 고를 때 train/val과 같은 이미지 id라서 뺀 문항이 2,547개, 내용 해시로 같은 사진이라 뺀 문항이 76개다.
- 3단계 dedup에서 val 35문항(사진 18장)을 뺐다. 3,407개였던 val이 3,372개가 됐다.

D+는 새 이미지 한 장에 한 문항을 배정한다. 실제 선별 행은 데이터를 생성할 때 `data/vqa/train_plus_added.jsonl`에, 선별 통계는 `data/vqa/plus_stats.json`에 저장된다(git 제외). 기본 인자로 다시 생성하면 같은 파일이 나온다(`train_plus_added.jsonl` sha256 `29c41b13…`, `train_plus.jsonl` sha256 `017a8a82…`).

| 원본 학습 분할 | 추가 문항 | 선별 조건 |
|---|---:|---|
| GQA train_balanced | 8,000 | 구조가 `query`인 개방형 공간 5,000개와 속성 3,000개. yes/no 답 제외 |
| TextVQA train | 8,000 | 응답자의 최빈 정답을 사용하고 unknown과 unanswerable 제외 |
| VQAv2 train | 2,000 | COCO train2014에서 셀 수 있는 대상의 개수를 묻는 질문으로, 정답에 응답자 5명 이상이 동의 |
| TallyQA train | 2,000 | 공식 train 주석 중 같은 COCO train2014 컬렉션의 계수 질문 |

수량 문항은 5~9개 2,800문항과 10~30개 1,200문항이다. 개수 질문은 `How many` 다음의 대상 명사와 질문 표현을 검사해 가격·측정값·수용 인원 질문을 거른다. 수량 두 출처는 COCO 이미지 ID를 함께 관리한다. 공식 주석과 선별 사진은 `--count-cache` 폴더에 캐시한다. [VQAv2 원본](https://visualqa.org/download.html) · [TallyQA 원본](https://github.com/manoja328/TallyQA_dataset)

저장된 이미지로 검사를 다시 실행하려면 다음 명령을 사용한다. 결과에는 기존 train과 val·test 사이에서 발견된 유사 후보도 따로 집계한다.

```bash
uv run --with pyarrow python scripts/audit_dplus.py --report data/vqa/dplus_audit.json
```

실험 E는 새로 내려받지 않고 `train_plus.jsonl`에서 30,000문항을 뽑아 `train_e.jsonl`과 `train_e_stats.json`을 만든다. seed가 같으면 결과가 같다(sha256 `4f0cdad4…`).

```bash
python scripts/make_e_split.py
```

자주 쓰는 옵션:

| 옵션 | 설명 |
|---|---|
| `--out data/vqa` | 저장 폴더 |
| `--steps` | `train`(보강 포함), `test`, `dedup`, `plus`(D+만 추가 생성) 중 실행할 작업을 선택한다 |
| `--overwrite` | 선택한 결과 파일이 이미 있을 때 다시 생성한다 |
| `--cap`, `--val-cap`, `--test-cap` | 최종 학습 목표에 적용할 선택적 상한 / 검증 상한(기본 400) / 테스트 상한(기본 200) |
| `--sources` | 특정 출처만 생성한다. 예를 들어 `--sources gqa --out data/gqa_only`는 GQA만 읽는다 |
| `--*-shards` | 기본 문항을 읽을 shard 수. 평가 및 보강에 사용할 후속 shard의 시작 위치도 결정한다 |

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
- JPEG 원본은 바이트 그대로 저장하고 다른 이미지 형식은 RGB JPEG(quality 92)로 변환한다.

**모델 입력 전처리.** [VQADataset](src/data/dataset.py)은 JSONL의 상대 경로로 이미지를 열고 RGB로 변환한다. [VQAPreprocessor](src/data/preprocess.py)는 D 설정에서 SigLIP2 processor로 이미지를 512×512로 변환·정규화하고, 질문을 토큰화해 이미지 자리 1,024개를 확보한다. 학습 시 정답과 EOS를 붙이고 해당 구간만 손실에 포함한다. [VQACollator](src/data/collator.py)는 배치 내 텍스트를 패딩하고 이미지 텐서를 쌓는다.

**D+ 누수 검사 범위.** 새 후보는 기존 train·val·test 및 먼저 채택한 추가 사진 전체와 비교한다. 동일 경로와 문항 ID를 제외하고 64비트 dHash 거리 ≤4, pHash 거리 ≤6, 또는 두 거리 모두 ≤10인 사진도 제외한다. val·test에는 pHash ≤8 또는 두 거리 모두 ≤12의 추가 기준을 적용한다. 검증 단계에서 저장된 JPEG를 다시 열어 파일 SHA-256과 RGB 픽셀 SHA-256까지 비교한다. 기존 54,726문항에 대한 이전 육안 대조에서는 val과 3쌍, test와 1쌍의 유사 촬영 장면이 있었다. 검증 결과는 위 `audit_dplus.py` 명령이 `--report`로 지정한 파일(`data/vqa/dplus_audit.json`)에 저장한다.

## 5. 평가 방법

`src/engine/predictor.py`, `src/metrics.py`, `src/data/postprocess.py`. 학습 노트북은 학습이 끝난 모델(메모리에 있는 모델)로 검증셋 전체에 답을 생성하고 채점한다.

```python
predictor = Predictor(model=vlm, tokenizer=tokenizer, device=device, max_new_tokens=32)
val_result = predictor.evaluate(generation_loader, references=generation_dataset.data)
val_result["metrics"]       # 유형별 지표, Macro, Micro
val_result["predictions"]   # 문항별 원본 출력, 최종 답변, 정답 여부
```

### 5-1. 생성

- greedy 생성(`do_sample=False`, `num_beams=1`), `max_new_tokens` 32다.
- 생성용 데이터는 `include_answer=False`로 전처리하고 왼쪽 패딩으로 묶는다.
- `Predictor`는 잘못된 설정이면 멈춘다: 배치에 `labels`가 있음(정답이 입력에 섞임), 왼쪽 패딩이 아님, DataLoader가 `shuffle=True`이거나 `drop_last=True`임, 데이터와 정답 개수가 다름.
- 평가 DataLoader는 순서가 고정돼 있어, 예측을 `dataset.data`(원본 JSONL 행)와 같은 순서로 비교한다.

### 5-2. 후처리와 정규화

1. **최종 답변 분리:** 마지막 `</think>` 뒤만 답으로 쓴다. 닫히지 않은 `<think>`가 남아 있으면 빈 답으로 처리한다. 원본 출력은 `raw_prediction`에 그대로 보관한다.
2. **정규화:** 유니코드 NFKC, 대소문자 통일(casefold), 공백 정리만 한다. 구두점과 관사는 지우지 않는다.
3. **정답 기준:** JSONL의 대표 정답(`answer`) 하나와 비교한다. 10명 응답을 쓰는 공식 VQAv2 soft accuracy와는 다르다.

### 5-3. 유형별 지표

| 유형 | 지표 | 계산 |
|---|---|---|
| 수량 (count) | Accuracy, MAE | 예측과 정답을 정수로 바꿔 비교한다. "two"와 "2"는 같은 답이다. 답 전체가 정수일 때만 변환하고, 문장 속 숫자는 뽑지 않는다. MAE는 정수로 바뀐 예측만으로 계산하고, 바뀐 비율(`numeric_coverage`)을 함께 기록한다 |
| 속성 (attribute) | Accuracy | 정규화 후 완전 일치 |
| 공간 (spatial) | Accuracy | 정규화 후 완전 일치 |
| 문자 (ocr) | EM, CER | EM은 정규화 후 완전 일치. CER은 모든 문항의 문자 편집 횟수 합 ÷ 정답 글자 수 합이다(문항별 비율의 평균이 아님) |

- **Macro:** 네 유형 정확도의 평균이다. 유형마다 문항 수가 달라도 같은 비중으로 반영되므로 대표 지표로 쓴다.
- **Micro:** 전체 문항 중 맞힌 비율이다.

### 5-4. 저장 파일

`src/run_info.py`의 `save_evaluation`이 출력 폴더에 두 파일을 저장한다.

- `val_predictions.jsonl`: 원본 JSONL 행에 `raw_prediction`, `prediction`, `normalized_*`, `correct`를 붙인 것이다. 수량은 `predicted_count`, `absolute_error`, 문자는 `character_edits`, `reference_characters`가 더 있다. 실패 사례 분석에 쓴다.
- `val_metrics.json`: `metrics`(위 지표)와 `metadata`(평가 데이터 파일명과 sha256, 문항 수, 백본 이름, 생성 설정, 소요 시간, GPU 환경)다. 어떤 데이터와 설정으로 나온 점수인지 함께 남긴다.

## 6. 전처리: VQAPreprocessor

`src/data/preprocess.py`. 샘플 하나(이미지, 질문, 정답)를 모델이 받을 텐서로 바꾼다. 프롬프트 규칙은 이 클래스에만 있다.

```python
preprocessor = VQAPreprocessor(tokenizer, image_processor, image_token_id,
                               num_image_tokens, system_prompt="", include_answer=True)
sample = preprocessor(image, question, answer)     # __call__
```

### 6-1. 프롬프트 구성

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

### 6-2. 토큰화와 이미지 자리 확장

프롬프트를 토큰화한 뒤 `<|image_pad|>` 한 개를 비전 인코더의 토큰 수만큼 늘린다.

```python
def _expand_image_tokens(self, input_ids):
    if input_ids.count(self.image_token_id) != 1:
        raise ValueError("입력 시퀀스에는 정확히 하나의 이미지 토큰이 있어야 합니다.")
    position = input_ids.index(self.image_token_id)
    return input_ids[:position] + [self.image_token_id] * self.num_image_tokens + input_ids[position + 1:]
```

```
[system 66토큰][<|im_start|>user\n][<|image_pad|> × 1024][\n질문<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n]
                                    └── 나중에 VLM이 이미지 임베딩으로 교체 ──┘
```

"What color is the cup?" 기준으로 템플릿 적용 직후 86토큰, 확장 후 1,109토큰이다.

### 6-3. 정답 붙이기와 label 마스킹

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
input_ids : [ 프롬프트 1,109개 ][ red ][ <|im_end|> ]      길이 1,111
labels    : [ -100 × 1,109     ][ red ][ <|im_end|> ]      ← 이 두 토큰만 loss
```

eos까지 label에 넣는 이유는 "답을 말한 뒤 멈추는 것"도 학습시켜야 하기 때문이다. 없으면 생성 때 `max_new_tokens`를 다 채울 때까지 이어 쓴다.

### 6-4. 이미지 전처리

```python
def preprocess_image(self, image):
    return self.image_processor(image, return_tensors="pt").pixel_values.squeeze(0)   # [3, 512, 512]
```

### 6-5. 두 가지 모드

모드는 정답 유무가 아니라 생성자의 `include_answer`가 결정한다. val.jsonl에도 정답이 들어 있으므로 "정답이 있어도 붙이지 않는" 모드가 따로 필요하다.

| | `include_answer=True` (학습, 검증 loss) | `include_answer=False` (생성) |
|---|---|---|
| `input_ids` | 프롬프트 + 정답 + eos | 프롬프트만 |
| `labels` | 프롬프트 -100, 정답+eos는 실제 id | 없음 |
| `attention_mask` | 전부 1 | 전부 1 |
| `pixel_values` | [3, 512, 512] | [3, 512, 512] |
| 넘어온 `answer` | 필수 | 무시 |

## 7. Dataset과 Collator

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
| `input_ids` [1118], [1111], … | pad 토큰(`<\|endoftext\|>`, 151643)으로 채움 | `[4, 1128]` |
| `attention_mask` | 채운 자리 0 | `[4, 1128]` |
| `labels` | 채운 자리 -100 | `[4, 1128]` |
| `pixel_values` [3, 512, 512] | 크기가 같아 `stack`만 | `[4, 3, 512, 512]` |

반환 dict의 키는 `VLM.forward` 인자명과 같아 `vlm(**batch)`로 바로 넘긴다.

주의: `max_length`는 현재 길이 제한으로 동작하지 않는다. `padding=True`는 "배치 내 최장 길이" 전략이라 `tokenizer.pad`가 `max_length`를 무시한다(`max_length=100`을 줘도 `[2, 1118]`이 그대로 나온다). 지금 입력은 약 1,130토큰이라 `None`으로 둔다.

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

## 8. 모델 구성

### VisionEncoder (`src/models/vision_encoder.py`)

SigLIP 비전 타워만 로드하고 동결한다. 출력은 마지막에서 두 번째 층의 패치 토큰(LLaVA 관례)이다. 토큰 수와 차원은 모델 config에서 계산하므로 하드코딩된 크기가 없다.

```python
self.model = SiglipVisionModel.from_pretrained(config.name, dtype=getattr(torch, config.dtype))
self.processor = AutoImageProcessor.from_pretrained(config.name)
self.model.requires_grad_(False)
self.train(mode=False)
self.hidden_size = self.model.config.hidden_size                                        # 1152
self.num_tokens = (self.model.config.image_size // self.model.config.patch_size) ** 2   # (512 // 16)^2 = 1024

def train(self, mode=True):          # 상위 모듈이 .train()을 불러도 인코더는 eval 유지
    super().train(mode)
    self.model.eval()
    return self

@torch.no_grad()
def forward(self, pixel_values):     # [B, 3, 512, 512] → [B, 1024, 1152]
    pixel_values = pixel_values.to(device=self.model.device, dtype=self.model.dtype)
    outputs = self.model(pixel_values=pixel_values, output_hidden_states=True, return_dict=True)
    return outputs.hidden_states[-2]
```

### Projector (`src/models/projector.py`)

직접 설계해 학습하는 모듈(B, D에서 학습, C에서는 B 가중치로 고정). LLaVA-1.5 방식 2층 MLP로, 비전 특징(1152)을 LLM 임베딩 차원(Qwen3-4B 기준 2560)으로 사상한다. 항상 fp32로 둔다.

```python
self.projection = nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU(), nn.Linear(output_dim, output_dim))
# 1152 → 2560 → 2560, 파라미터 9,507,840개
```

### LanguageModel (`src/models/language_model.py`)

Qwen3를 로드하고 동결한다. 임베딩 조회, forward, greedy generate만 감싼다. C, D에서는 노트북이 `get_peft_model`로 `self.model`에 LoRA를 붙인다. 프롬프트 구성은 `VQAPreprocessor`로 옮겼으므로 여기에는 없다.

```python
IMAGE_PLACEHOLDER = "<|image_pad|>"

def embed(self, input_ids):                       # [B, L] → [B, L, 2560]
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
    image_features = self.vision_encoder(pixel_values)                          # [B, 1024, 1152]
    projector_weight = next(self.projector.parameters())
    image_features = image_features.to(device=projector_weight.device, dtype=projector_weight.dtype)
    image_embeds = self.projector(image_features).to(device=embedding_weight.device,
                                                     dtype=embedding_weight.dtype)   # [B, 1024, 2560]

    if input_ids.shape[0] != image_embeds.shape[0]:
        raise ValueError("이미지와 텍스트의 배치 크기가 다릅니다.")

    # 2. 텍스트 임베딩과 이미지 자리 마스크
    text_embeds = llm.embed(input_ids)                                           # [B, L, 2560]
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

- `masked_scatter`는 마스크가 True인 위치를 행 우선 순서로 채우므로 샘플 i의 1,024개 자리에 `image_embeds[i]`가 순서대로 들어간다.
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

## 9. VLM 실행 과정


### 샘플 하나의 경로

`train.jsonl`의 첫 샘플(TextVQA, 질문 "what is the name of the conference?", 정답 "drones and aerial robotics conference")이 지나가는 경로. 현재 설정(yaml의 시스템 프롬프트, so400m-patch16-512, Qwen3-4B 토크나이저)으로 잰 값이다.

| 단계 | 담당 | 결과 |
|---|---|---|
| 1 | Dataset | PIL 이미지(1024×683, RGB), 질문, 정답 |
| 2 | Preprocessor (이미지) | `pixel_values` [3, 512, 512] |
| 3 | Preprocessor (텍스트) | 템플릿 적용 → 88토큰 (이미지 자리 1개) |
| 4 | Preprocessor (텍스트) | 자리 확장 → 프롬프트 1,111토큰 |
| 5 | Preprocessor (학습만) | 정답 6토큰 + eos → `input_ids` [1118], `labels` 앞 1,111개 -100 |
| 6 | Collator | 배치 최장 길이로 패딩 → `[4, 1128]`, 이미지 `[4, 3, 512, 512]` |
| 7 | VLM | `embed(input_ids)` → 1,024자리 치환 → Qwen3 forward → loss (학습) / 토큰 생성 (추론) |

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

## 10. 학습 루프: Trainer

`src/engine/trainer.py`. HF `Trainer`나 `SFTTrainer` 대신 직접 작성한 루프다. B, C, D 노트북이 같은 Trainer를 쓰고, 무엇을 학습할지는 `requires_grad`로만 정한다.

```python
trainable = [p for p in vlm.parameters() if p.requires_grad]   # B: Projector, C: LoRA, D: 둘 다
optimizer = torch.optim.AdamW(trainable, lr=config["optimizer"]["lr"], weight_decay=0.0)
total_steps = len(train_loader) * epochs
scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.05), total_steps)

trainer = Trainer(model=vlm, optimizer=optimizer, train_loader=train_loader, val_loader=val_loader,
                  scheduler=scheduler, device=device, max_grad_norm=1.0, patience=1, min_delta=0.001)
history = trainer.fit(epochs=epochs)    # epoch별 train_loss, val_loss, lr
```

| 동작 | 내용 |
|---|---|
| 한 step | `zero_grad` → forward → `backward` → gradient clipping → `optimizer.step` → `scheduler.step`. 배치마다 한 번 갱신한다(gradient accumulation 없음) |
| epoch loss | train과 val 모두 배치 loss를 정답 토큰 수로 가중 평균한다. 답 길이가 다른 배치가 섞여도 문항이 아니라 토큰 기준으로 공정하게 평균된다 |
| early stopping | `val_loss < best - min_delta`이면 개선으로 본다. `patience`번 연속 개선이 없으면 멈춘다 |
| best 가중치 복원 | 개선될 때마다 `requires_grad=True`인 파라미터만 CPU에 복사해 둔다. 끝났을 때 마지막 epoch이 best가 아니면 그 가중치로 되돌린다. LoRA를 붙이면 자동으로 포함된다 |
| 안전장치 | `labels`가 없거나, 정답 토큰이 0개이거나, loss·gradient가 NaN/Inf이면 예외를 낸다 |

예를 들어 B는 epoch 3의 val loss(0.7271)가 epoch 2(0.7017)보다 나빠서, 학습이 끝난 뒤 epoch 2 가중치로 복원했다. 노트북은 복원된 가중치를 저장하고 평가한다.

- `vlm.train()`을 불러도 `VisionEncoder.train()` 오버라이드 때문에 SigLIP은 eval로 남는다.
- 인코더 forward는 `no_grad`라 활성값을 저장하지 않고, LLM 원본은 `requires_grad=False`라 기울기를 저장하지 않는다. 역전파는 LLM을 통과해 Projector(와 LoRA)에서 끝난다.
- 저장할 때는 `vlm.projector.state_dict()`와 PEFT adapter만 저장한다. 인코더와 LLM 원본은 저장하지 않는다.
- HF `Trainer`로도 돌릴 수 있지만(`remove_unused_columns=False`, 전체 모델 저장 방지 필요), 무엇을 동결하고 학습하는지가 코드에 드러나도록 직접 작성한 루프를 쓴다. `SFTTrainer`는 자체 전처리를 강제해 이 구조와 맞지 않는다.

## 11. 검증 방법

각 단계가 올바른지 확인할 때 쓰는 점검 항목.

```python
# 전처리: 이미지 자리 수와 label 구간
batch = collator([train_dataset[0], train_dataset[1]])
(batch["input_ids"] == image_token_id).sum(dim=1)                   # 샘플마다 num_image_tokens (현재 1024)
tokenizer.decode(batch["labels"][0][batch["labels"][0] != -100])    # '정답<|im_end|>'

# 동결: 학습 대상이 projector뿐인지
[n for n, p in vlm.named_parameters() if p.requires_grad]            # 전부 projector.*

# 왼쪽 패딩: 배치 생성 == 단일 생성
batched = vlm.generate(**collate_left([s0, s1]))
single = [vlm.generate(**collate_left([s])) for s in (s0, s1)]       # 디코드 결과가 같아야 함

# 학습: 배치 loss == 단일 loss 평균 (정답 토큰 수가 같을 때)
```

확인된 결과. 로컬에서 작은 모델(Qwen3-0.6B, so400m-patch14-384, fp32, MPS)로 확인했으므로 모양과 이미지 자리 수가 현재 설정과 다르다:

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

## 12. 비전 인코더 교체

SigLIP 계열 안에서는 yaml의 `vision_encoder.name`만 바꾸면 된다. 크기 관련 값이 전부 인코더 config에서 파생되기 때문이다.

```
num_tokens  = (image_size // patch_size) ** 2   → Preprocessor가 그 수만큼 자리 확장
hidden_size = config.hidden_size               → Projector(input_dim)
processor   = AutoImageProcessor(name)         → 입력 해상도 자동 리사이즈
```

| | so400m-patch16-512 (현재) | so400m-patch14-384 (로컬 확인용) | base-patch16-224 (교체 검증) |
|---|---|---|---|
| `pixel_values` | [B, 3, 512, 512] | [B, 3, 384, 384] | [B, 3, 224, 224] |
| 인코더 출력 | [B, 1024, 1152] | [B, 729, 1152] | [B, 196, 768] |
| Projector 입력 차원 | 1152 | 1152 | 768 |

전처리와 인코더의 토큰 수가 어긋나면 `vlm.py`의 자리 수 검사가 `ValueError`를 낸다.

코드 수정이 필요한 경우:

| 교체 대상 | 문제 | 수정 |
|---|---|---|
| CLIP | `SiglipVisionModel`로 로드 불가, 출력 첫 토큰이 CLS | `CLIPVisionModel`로 로드, `hidden_states[-2][:, 1:]` |
| DINOv2 | CLS (+ register 토큰) | `AutoModel`, 앞쪽 prefix 토큰 제거 |
| SigLIP2 NaFlex | 이미지마다 토큰 수가 달라짐 | 고정 토큰 수 구조와 맞지 않음. 고정 해상도 변형 사용 |

인코더를 바꾸면 Projector 입력 차원이 달라지므로 학습한 `projector.pt`는 재사용할 수 없다. 인코더 비교 실험은 인코더마다 B를 따로 돌린다.

## 13. 남은 작업

| 작업 | 상태 |
|---|---|
| 실험 A~D 학습·평가 | 완료 ([결과 요약](#결과-요약)) |
| 최종 모델 선택 | D (Hub `vlm-d-joint`) |
| 최종 모델 D를 `test.jsonl`(1,800문항)로 한 번 평가 | 예정 |
| 시연용 추론 스크립트 (이미지 폴더 + 직접 입력한 질문 → 결과 CSV) | 예정 |

- 검증셋은 best epoch 선택과 실험 비교에 썼기 때문에, 최종 성능은 학습·선택에 쓰지 않은 test셋으로 보고한다.
- 검증셋 3,372문항이면 정확도 60% 근처에서 95% 신뢰구간이 약 ±1.7%p다. 문자 유형(399문항)은 약 ±4.8%p라, 실험 간 차이가 작을 때는 같은 문항에서 한쪽만 맞힌 개수로 비교한다.
