"""
VQA 데이터 다운로드·정리 스크립트 (train / val / test를 한 번에 만든다)

공개 VQA 데이터셋의 일부 shard를 HF Hub에서 받아 네 유형(count / attribute / spatial / ocr)으로 정리한다.
결과: data/vqa/{train,val,test}.jsonl, stats.json, test_stats.json, images/<source>/<id>.jpg
      (4단계는 train.jsonl에 문항을 추가하고, 추가분 기록 train_extra.jsonl과 extra_stats.json을 남긴다)

실행:  uv run --with pyarrow python scripts/download_data.py
       (단계 일부만: --steps train test dedup extra 중 선택. 기본은 네 단계를 이 순서대로 모두 실행)

단계
  1) train : 출처별 shard에서 train / val 문항을 고른다.
             GQA·TextVQA는 공식 분할을 쓰고, 나머지는 이미지 id 해시로 9:1 분할한다.
  2) test  : 1단계가 쓰지 않은 shard(또는 이미지)에서 출처×유형별 200문항, 이미지당 1문항을 고른다.
             train/val과 같은 이미지 id이거나 내용 해시(dHash)가 거의 같은 사진은 뺀다.
  3) dedup : val 중 train과 같은 사진(출처가 달라도, 예: TallyQA와 GQA의 Visual Genome 사진)을 쓰는 문항을 뺀다.
  4) extra : 1~3단계가 쓰지 않은 shard에서 새 이미지의 문항을 골라 train.jsonl에 추가한다.
             train/val/test와 이미지 id가 같거나 val/test와 내용 해시가 거의 같은 사진은 뺀다.
             val.jsonl, test.jsonl은 바꾸지 않는다.
  5) plus  : (기본 실행에 포함되지 않음. --steps plus로 따로 실행) 1~4단계 결과에 없는 새 이미지에서
             실사 공간(GQA)과 OCR(TextVQA) 문항만 더 골라 train_plus.jsonl을 따로 만든다.
             train.jsonl·val.jsonl·test.jsonl은 바꾸지 않으므로 A~D 실험 데이터가 그대로 남는다.
             GQA 공간 문항은 정답 종류(물체 이름 / 방향 / yes·no)별 상한을 두어 물체 이름 답을 늘린다.

출처별 사용 shard (기본값)
  출처     | train / val                               | test
  GQA      | val_balanced 이미지 0~2 → train, testdev → val | val_balanced 중 train에 안 쓰인 이미지
  VQAv2    | validation 0~9                            | validation 10, 11
  TallyQA  | test 0~1                                  | test 2
  TextVQA  | train 0~3 → train, validation 0 → val     | validation 1
  CLEVR    | val 0~1                                   | val 2

extra 단계 shard (목표 문항 수를 채울 때까지 앞에서부터 차례로 읽는다)
  GQA train_balanced 0~ / VQAv2 validation 12~ / TallyQA test 3~ / TextVQA train 4~ / CLEVR val 3~

JSONL 한 줄 = {"id", "image", "question", "answer", "answers", "type", "source", "split"}
  image   : data/vqa 기준 상대 경로
  answer  : 학습 타깃(소문자, 짧은 답). count는 숫자 문자열
  answers : 원본 정답 후보 목록(OCR EM 투표, 분석용)

재현성: 시드(0)와 해시 분할을 쓰므로 같은 인자로 빈 폴더에 실행하면 같은 결과가 나온다.
단, HF 데이터셋 저장소가 업데이트되면 달라질 수 있다.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

SEED = 0
TYPES = ("count", "attribute", "spatial", "ocr")
STEPS = ("train", "test", "dedup", "extra", "plus")
DEFAULT_STEPS = ("train", "test", "dedup", "extra")   # plus는 A~D 데이터를 바꾸지 않는 별도 단계라 기본 실행에서 뺀다

GQA_REPO = "lmms-lab/GQA"
VQAV2_REPO = "lmms-lab/VQAv2"
TALLYQA_REPO = "vikhyatk/tallyqa-test"
TEXTVQA_REPO = "lmms-lab/textvqa"
CLEVR_REPO = "kevinnejad/clevr_val"

SPATIAL_RE = re.compile(
    r"\b(left|right|behind|in front|front of|above|below|under|beneath|on top|top of|"
    r"next to|beside|near|inside|outside|between|bottom|top|side of)\b", re.I)


# ============================================================================= 공통 유틸
def literal(v):
    """parquet에 문자열로 저장된 python 리터럴(list/dict)을 복원한다."""
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    return v


def img_bytes(v) -> bytes:
    return v["bytes"] if isinstance(v, dict) else v


def is_jpeg(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff"


def split_by_hash(key: str, val_ratio: float) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000
    return "val" if h < val_ratio * 1000 else "train"


def majority(answers: list[str]) -> str:
    return collections.Counter(a.strip().lower() for a in answers if a and a.strip()).most_common(1)[0][0]


def shard(repo: str, filename: str):
    """HF Hub에서 parquet 파일 하나를 받아(캐시 사용) 행을 dict로 하나씩 돌려준다."""
    path = hf_hub_download(repo, filename, repo_type="dataset")
    pf = pq.ParquetFile(path)
    print(f"  [{repo}] {filename} rows={pf.metadata.num_rows}", flush=True)
    for rg in range(pf.num_row_groups):
        yield from pf.read_row_group(rg).to_pylist()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- 출처별 유형 분류 (train/test 공통 규칙)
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


def gqa_questions_by_image(q_file: str) -> dict[str, list]:
    by_image: dict[str, list] = collections.defaultdict(list)
    for r in shard(GQA_REPO, q_file):
        typ = gqa_type(r)
        if typ is not None:
            by_image[r["imageId"]].append((typ, r))
    return by_image


# ----------------------------------------------------------------------------- 이미지 내용 해시 (중복 사진 판별)
def dhash(image: Image.Image) -> int:
    """9x8 흑백 축소 후 가로 인접 픽셀 대소 비교 → 64bit. 재인코딩·리사이즈에 강하다."""
    g = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class NearDuplicateIndex:
    """이미지 해시 모음. 해밍 거리 max_distance 이하면 같은 사진으로 본다."""

    def __init__(self, hashes: list[int], max_distance: int):
        self.hashes = np.array(hashes, dtype=np.uint64)
        self.max_distance = max_distance

    def is_duplicate(self, h: int) -> bool:
        x = np.bitwise_xor(self.hashes, np.uint64(h))
        distances = _POPCOUNT[x.view(np.uint8)].reshape(-1, 8).sum(axis=1)
        return bool((distances <= self.max_distance).any())

    def add(self, h: int):
        self.hashes = np.append(self.hashes, np.uint64(h))


class ImageHasher:
    """저장된 이미지의 dHash를 계산하고, 같은 실행 안에서는 다시 계산하지 않는다."""

    def __init__(self, root: Path):
        self.root = root
        self.cache: dict[str, int] = {}

    def __call__(self, rel: str) -> int:
        if rel not in self.cache:
            with Image.open(self.root / rel) as im:
                self.cache[rel] = dhash(im)
        return self.cache[rel]


# ============================================================================= 1단계: train / val
class TrainValWriter:
    def __init__(self, out: Path, cap: int, val_cap: int, rng: random.Random):
        self.out = out
        self.cap, self.val_cap = cap, val_cap
        self.rng = rng
        self.rows: dict[str, list] = {"train": [], "val": []}
        self.count = collections.Counter()  # (source, type, split) → 개수
        self.saved_images: set[str] = set()

    def full(self, source, typ, split) -> bool:
        limit = self.cap if split == "train" else self.val_cap
        return self.count[(source, typ, split)] >= limit

    def save_image(self, source: str, image_id: str, data: bytes) -> str:
        rel = f"images/{source}/{image_id}.jpg"
        if rel in self.saved_images:
            return rel
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if is_jpeg(data):                       # 이미 JPEG → 그대로 저장
                path.write_bytes(data)
            else:                                   # PNG 등 → JPEG 변환
                Image.open(io.BytesIO(data)).convert("RGB").save(path, quality=92)
        self.saved_images.add(rel)
        return rel

    def add(self, *, source, typ, split, image_id, data, question, answer, answers=None, qid=None) -> bool:
        answer = str(answer).strip().lower()
        if not answer or self.full(source, typ, split):
            return False
        rel = self.save_image(source, image_id, data)
        self.rows[split].append({
            "id": f"{source}_{qid if qid is not None else len(self.rows[split])}",
            "image": rel, "question": question.strip(), "answer": answer,
            "answers": answers, "type": typ, "source": source, "split": split,
        })
        self.count[(source, typ, split)] += 1
        return True

    def flush(self) -> dict:
        for split, rows in self.rows.items():
            self.rng.shuffle(rows)
            write_jsonl(self.out / f"{split}.jsonl", rows)
        stats = {f"{s}/{t}/{sp}": n for (s, t, sp), n in sorted(self.count.items())}
        stats["images"] = len(self.saved_images)
        (self.out / "stats.json").write_text(json.dumps(stats, indent=2))
        return stats


def train_gqa(w: TrainValWriter, a):
    """GQA balanced: val_balanced → train, testdev → val. 이미지당 유형별 최대 2문항."""
    plan = {
        "train": ("val_balanced_instructions/val-00000-of-00001.parquet",
                  [f"val_balanced_images/val-{i:05d}-of-00003.parquet" for i in range(a.gqa_image_shards)]),
        "val": ("testdev_balanced_instructions/testdev-00000-of-00001.parquet",
                ["testdev_balanced_images/testdev-00000-of-00001.parquet"]),
    }
    for split, (q_file, img_files) in plan.items():
        by_image = gqa_questions_by_image(q_file)
        for f in img_files:
            for img in shard(GQA_REPO, f):
                qs = by_image.get(img["id"])
                if not qs:
                    continue
                w.rng.shuffle(qs)
                per_type = collections.Counter()
                for typ, r in qs:
                    if per_type[typ] >= 2:          # 이미지당 유형별 최대 2문항 → 다양성
                        continue
                    if w.add(source="gqa", typ=typ, split=split, image_id=img["id"], data=img_bytes(img["image"]),
                             question=r["question"], answer=r["answer"], qid=r["id"]):
                        per_type[typ] += 1


def train_vqav2(w: TrainValWriter, a):
    for i in range(a.vqav2_shards):
        for r in shard(VQAV2_REPO, f"data/validation-{i:05d}-of-00068.parquet"):
            ans = r["multiple_choice_answer"].strip().lower()
            typ = vqav2_type(r["question_type"], ans)
            if typ is None:
                continue
            answers = [x["answer"] for x in literal(r["answers"])]
            w.add(source="vqav2", typ=typ, split=split_by_hash(f"vqav2{r['image_id']}", a.val_ratio),
                  image_id=str(r["image_id"]), data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def train_tallyqa(w: TrainValWriter, a):
    """TallyQA: 실사진 counting. 이미지당 최대 2문항."""
    for i in range(a.tallyqa_shards):
        for k, r in enumerate(shard(TALLYQA_REPO, f"data/test-{i:05d}-of-00019.parquet")):
            image_id = f"{i:02d}_{k:05d}"
            split = split_by_hash("tallyqa" + image_id, a.val_ratio)
            qas = literal(r["qa"])
            w.rng.shuffle(qas)
            for j, qa in enumerate(qas[:2]):
                w.add(source="tallyqa", typ="count", split=split, image_id=image_id, data=img_bytes(r["image"]),
                      question=qa["question"], answer=str(qa["answer"]), qid=f"{image_id}_{j}")


def train_textvqa(w: TrainValWriter, a):
    files = [("train", f"data/train-{i:05d}-of-00020.parquet") for i in range(a.textvqa_train_shards)] + \
            [("val", f"data/validation-{i:05d}-of-00003.parquet") for i in range(a.textvqa_val_shards)]
    for split, f in files:
        for r in shard(TEXTVQA_REPO, f):
            picked = textvqa_answer(r)
            if picked is None:
                continue
            ans, answers = picked
            w.add(source="textvqa", typ="ocr", split=split, image_id=r["image_id"], data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def train_clevr(w: TrainValWriter, a):
    for i in range(a.clevr_shards):
        for k, r in enumerate(shard(CLEVR_REPO, f"shard_{i:05d}.parquet")):
            typ = clevr_type(r["question_type"], r["question"])
            if typ is None:
                continue
            image_id = Path(r["filename"]).stem
            w.add(source="clevr", typ=typ, split=split_by_hash("clevr" + image_id, a.val_ratio),
                  image_id=image_id, data=img_bytes(r["image"]), question=r["question"], answer=r["answer"],
                  qid=f"{i}_{k}")


TRAIN_SOURCES = {"gqa": train_gqa, "vqav2": train_vqav2, "tallyqa": train_tallyqa,
                 "textvqa": train_textvqa, "clevr": train_clevr}


def build_train_val(out: Path, a):
    print("\n#### 1단계: train / val", flush=True)
    w = TrainValWriter(out, a.cap, a.val_cap, random.Random(SEED))
    for name in a.sources:
        print(f"== {name}", flush=True)
        TRAIN_SOURCES[name](w, a)
    stats = w.flush()
    print(json.dumps(stats, indent=2))
    print(f"train={len(w.rows['train'])} val={len(w.rows['val'])} images={len(w.saved_images)} -> {out}")


# ============================================================================= 2단계: test
class TestWriter:
    def __init__(self, out: Path, cap: int, used_ids: dict[str, set], index: NearDuplicateIndex):
        self.out, self.cap = out, cap
        self.used_ids = used_ids                  # 출처별 train/val 이미지 id
        self.index = index                        # train/val(+ 이미 고른 test) 이미지 해시
        self.rows: list[dict] = []
        self.count = collections.Counter()        # (source, type) → 개수
        self.skipped = collections.Counter()      # 제외 사유별 개수
        self.taken_images: set[tuple[str, str]] = set()

    def full(self, source: str, typ: str) -> bool:
        return self.count[(source, typ)] >= self.cap

    def add(self, *, source, typ, image_id, data, question, answer, answers=None, qid=None) -> bool:
        answer = str(answer).strip().lower()
        if not answer or self.full(source, typ):
            return False
        if image_id in self.used_ids.get(source, set()):
            self.skipped["same id as train/val"] += 1
            return False
        if (source, image_id) in self.taken_images:      # test 안에서도 이미지당 1문항
            return False

        image = Image.open(io.BytesIO(data)).convert("RGB")
        h = dhash(image)
        if self.index.is_duplicate(h):
            self.skipped["near-duplicate image"] += 1
            return False

        rel = f"images/{source}/{image_id}.jpg"
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if is_jpeg(data):
            path.write_bytes(data)                         # JPEG 원본 그대로
        else:
            image.save(path, quality=92)

        self.index.add(h)
        self.taken_images.add((source, image_id))
        self.rows.append({"id": f"{source}_test_{qid if qid is not None else len(self.rows)}",
                          "image": rel, "question": question.strip(), "answer": answer,
                          "answers": answers, "type": typ, "source": source, "split": "test"})
        self.count[(source, typ)] += 1
        return True

    def flush(self, seed: int) -> dict:
        random.Random(seed).shuffle(self.rows)
        write_jsonl(self.out / "test.jsonl", self.rows)
        stats = {f"{s}/{t}": n for (s, t), n in sorted(self.count.items())}
        stats["total"] = len(self.rows)
        stats["skipped"] = dict(self.skipped)
        (self.out / "test_stats.json").write_text(json.dumps(stats, indent=2))
        return stats


# test는 1단계가 쓴 shard 바로 다음 shard를 쓴다 (GQA는 같은 shard의 남은 이미지).
def test_gqa(w: TestWriter, a, rng: random.Random):
    by_image = gqa_questions_by_image("val_balanced_instructions/val-00000-of-00001.parquet")
    for i in range(a.gqa_image_shards):
        for img in shard(GQA_REPO, f"val_balanced_images/val-{i:05d}-of-00003.parquet"):
            qs = by_image.get(img["id"])
            if not qs:
                continue
            typ, r = rng.choice(qs)
            w.add(source="gqa", typ=typ, image_id=img["id"], data=img_bytes(img["image"]),
                  question=r["question"], answer=r["answer"], qid=r["id"])


def test_vqav2(w: TestWriter, a, rng: random.Random):
    for i in range(a.vqav2_shards, a.vqav2_shards + 2):
        for r in shard(VQAV2_REPO, f"data/validation-{i:05d}-of-00068.parquet"):
            ans = r["multiple_choice_answer"].strip().lower()
            typ = vqav2_type(r["question_type"], ans)
            if typ is None:
                continue
            w.add(source="vqav2", typ=typ, image_id=str(r["image_id"]), data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=[x["answer"] for x in literal(r["answers"])],
                  qid=r["question_id"])


def test_tallyqa(w: TestWriter, a, rng: random.Random):
    i = a.tallyqa_shards
    for k, r in enumerate(shard(TALLYQA_REPO, f"data/test-{i:05d}-of-00019.parquet")):
        qa = rng.choice(literal(r["qa"]))
        w.add(source="tallyqa", typ="count", image_id=f"{i:02d}_{k:05d}", data=img_bytes(r["image"]),
              question=qa["question"], answer=str(qa["answer"]), qid=f"{i:02d}_{k:05d}")


def test_textvqa(w: TestWriter, a, rng: random.Random):
    i = a.textvqa_val_shards
    for r in shard(TEXTVQA_REPO, f"data/validation-{i:05d}-of-00003.parquet"):
        picked = textvqa_answer(r)
        if picked is None:
            continue
        ans, answers = picked
        w.add(source="textvqa", typ="ocr", image_id=r["image_id"], data=img_bytes(r["image"]),
              question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def test_clevr(w: TestWriter, a, rng: random.Random):
    i = a.clevr_shards
    for k, r in enumerate(shard(CLEVR_REPO, f"shard_{i:05d}.parquet")):
        typ = clevr_type(r["question_type"], r["question"])
        if typ is None:
            continue
        w.add(source="clevr", typ=typ, image_id=Path(r["filename"]).stem, data=img_bytes(r["image"]),
              question=r["question"], answer=r["answer"], qid=f"{i}_{k}")


TEST_SOURCES = {"gqa": test_gqa, "vqav2": test_vqav2, "tallyqa": test_tallyqa,
                "textvqa": test_textvqa, "clevr": test_clevr}


def build_test(out: Path, a, hasher: ImageHasher):
    print("\n#### 2단계: test", flush=True)
    used_ids, images = collections.defaultdict(set), set()
    for split in ("train", "val"):
        for r in read_jsonl(out / f"{split}.jsonl"):
            used_ids[r["source"]].add(Path(r["image"]).stem)
            images.add(r["image"])
    images = sorted(images, key=lambda rel: out / rel)
    print(f"train/val 이미지 {len(images)}장 해시 계산 중...", flush=True)
    index = NearDuplicateIndex([hasher(rel) for rel in images], a.max_distance)

    w = TestWriter(out, a.test_cap, used_ids, index)
    rng = random.Random(SEED)
    for name in a.sources:
        print(f"== {name}", flush=True)
        TEST_SOURCES[name](w, a, rng)
    stats = w.flush(SEED)
    print(json.dumps(stats, indent=2))


# ============================================================================= 3단계: val 중복 제거
def dedup_val(out: Path, a, hasher: ImageHasher):
    """val 중 train과 같은 사진을 쓰는 문항을 뺀다. 여러 번 실행해도 결과가 같다."""
    print("\n#### 3단계: val 중복 제거", flush=True)
    train, val = read_jsonl(out / "train.jsonl"), read_jsonl(out / "val.jsonl")
    train_index = NearDuplicateIndex([hasher(p) for p in sorted({r["image"] for r in train})], a.max_distance)
    duplicate_images = {p for p in sorted({r["image"] for r in val}) if train_index.is_duplicate(hasher(p))}

    kept = [r for r in val if r["image"] not in duplicate_images]
    removed = [r for r in val if r["image"] in duplicate_images]
    print(f"train과 같은 사진: {len(duplicate_images)}장 → 제거 문항 {len(removed)}개, 남은 val {len(kept)}개")
    print("제거 (source/type):", dict(collections.Counter(f"{r['source']}/{r['type']}" for r in removed)))
    if not removed:
        return

    write_jsonl(out / "val.jsonl", kept)

    # stats.json의 val 개수를 다시 계산
    stats_path = out / "stats.json"
    stats = json.loads(stats_path.read_text())
    stats = {k: v for k, v in stats.items() if not k.endswith("/val")}
    for key, n in collections.Counter(f"{r['source']}/{r['type']}/val" for r in kept).items():
        stats[key] = n
    stats["val_removed_as_train_duplicate"] = stats.get("val_removed_as_train_duplicate", 0) + len(removed)
    stats_path.write_text(json.dumps(dict(sorted(stats.items())), indent=2))


# ============================================================================= 4단계: train 추가
# 출처×유형별 추가 문항 수. 정확도가 낮은 유형(공간, 문자)과 실사진 출처에 더 많이 배정했다.
EXTRA_CAPS = {
    ("gqa", "attribute"): 3000, ("gqa", "spatial"): 4000,
    ("vqav2", "attribute"): 3000, ("vqav2", "count"): 2000,
    ("textvqa", "ocr"): 6000,
    ("tallyqa", "count"): 2000,
    ("clevr", "count"): 1000, ("clevr", "spatial"): 1000,
}
# 이미지 하나에서 유형별로 고를 최대 문항 수. 문항보다 서로 다른 이미지 수를 늘리는 것이 목적이다.
EXTRA_PER_IMAGE = {"gqa": 1, "vqav2": 1, "textvqa": 2, "tallyqa": 1, "clevr": 1}


class ExtraWriter:
    """기존 train/val/test와 겹치지 않는 새 이미지에서만 train 문항을 추가한다."""

    def __init__(self, out: Path, used_ids: dict[str, set], index: NearDuplicateIndex, rng: random.Random,
                 caps: dict | None = None, per_image: dict | None = None, kind_caps: dict | None = None):
        self.out = out
        self.caps = EXTRA_CAPS if caps is None else caps                  # (source, type) → 목표 문항 수
        self.per_image_cap = EXTRA_PER_IMAGE if per_image is None else per_image
        self.kind_caps = kind_caps or {}          # (source, type) → {정답 종류: 상한}. 없으면 종류를 보지 않는다
        self.kind_count = collections.Counter()   # (source, type, 정답 종류) → 개수
        self.used_ids = used_ids                  # 출처별 train/val/test 이미지 id
        self.index = index                        # val/test 이미지 해시 (내용이 같은 사진 차단)
        self.rng = rng
        self.rows: list[dict] = []
        self.count = collections.Counter()        # (source, type) → 개수
        self.per_image = collections.Counter()    # (source, image_id, type) → 개수
        self.image_ok: dict[tuple[str, str], bool] = {}
        self.skipped = collections.Counter()
        self.shards: dict[str, list[str]] = collections.defaultdict(list)

    def full(self, source: str, typ: str | None = None) -> bool:
        keys = [k for k in self.caps if k[0] == source and (typ is None or k[1] == typ)]
        return all(self.count[k] >= self.caps[k] for k in keys)

    def _check_image(self, source: str, image_id: str, data: bytes) -> bool:
        """처음 보는 이미지면 id·내용 해시로 기존 데이터와 겹치는지 확인하고 저장한다."""
        key = (source, image_id)
        if key in self.image_ok:
            return self.image_ok[key]
        ok = False
        if image_id in self.used_ids.get(source, set()):
            self.skipped["same id as train/val/test"] += 1
        else:
            image = Image.open(io.BytesIO(data)).convert("RGB")
            if self.index.is_duplicate(dhash(image)):
                self.skipped["near-duplicate of val/test image"] += 1
            else:
                path = self.out / f"images/{source}/{image_id}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                if is_jpeg(data):
                    path.write_bytes(data)                 # JPEG 원본 그대로
                else:
                    image.save(path, quality=92)
                ok = True
        self.image_ok[key] = ok
        return ok

    def add(self, *, source, typ, image_id, data, question, answer, answers=None, qid=None,
            kind: str | None = None) -> bool:
        answer = str(answer).strip().lower()
        if not answer or (source, typ) not in self.caps or self.full(source, typ):
            return False
        kinds = self.kind_caps.get((source, typ))
        if kinds is not None and self.kind_count[(source, typ, kind)] >= kinds.get(kind, 0):
            return False                          # 이 정답 종류의 상한을 채웠다 (같은 이미지의 다른 문항은 계속 본다)
        if self.per_image[(source, image_id, typ)] >= self.per_image_cap[source]:
            return False
        if not self._check_image(source, image_id, data):
            return False
        self.kind_count[(source, typ, kind)] += 1
        self.rows.append({"id": f"{source}_{qid}", "image": f"images/{source}/{image_id}.jpg",
                          "question": question.strip(), "answer": answer, "answers": answers,
                          "type": typ, "source": source, "split": "train"})
        self.count[(source, typ)] += 1
        self.per_image[(source, image_id, typ)] += 1
        return True


# 추가 문항은 1~3단계가 쓰지 않은 shard에서만 고른다. 정해진 순서로 shard를 읽다가 목표 수를 채우면 멈춘다.
def extra_gqa(w: ExtraWriter, a):
    """GQA train_balanced (1~3단계는 val_balanced·testdev만 사용)."""
    by_image = gqa_questions_by_image("train_balanced_instructions/train-00000-of-00001.parquet")
    for i in range(21):
        if w.full("gqa"):
            break
        f = f"train_balanced_images/train-{i:05d}-of-00021.parquet"
        w.shards["gqa"].append(f)
        for img in shard(GQA_REPO, f):
            qs = by_image.get(img["id"])
            if not qs:
                continue
            w.rng.shuffle(qs)
            for typ, r in qs:
                w.add(source="gqa", typ=typ, image_id=img["id"], data=img_bytes(img["image"]),
                      question=r["question"], answer=r["answer"], qid=r["id"],
                      kind=spatial_answer_kind(r["answer"]) if typ == "spatial" else None)


def extra_vqav2(w: ExtraWriter, a):
    for i in range(a.vqav2_shards + 2, 68):              # +2: test가 쓰는 shard
        if w.full("vqav2"):
            break
        f = f"data/validation-{i:05d}-of-00068.parquet"
        w.shards["vqav2"].append(f)
        for r in shard(VQAV2_REPO, f):
            ans = r["multiple_choice_answer"].strip().lower()
            typ = vqav2_type(r["question_type"], ans)
            if typ is None:
                continue
            w.add(source="vqav2", typ=typ, image_id=str(r["image_id"]), data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=[x["answer"] for x in literal(r["answers"])],
                  qid=r["question_id"])


def extra_tallyqa(w: ExtraWriter, a):
    for i in range(a.tallyqa_shards + 1, 19):            # +1: test가 쓰는 shard
        if w.full("tallyqa"):
            break
        f = f"data/test-{i:05d}-of-00019.parquet"
        w.shards["tallyqa"].append(f)
        for k, r in enumerate(shard(TALLYQA_REPO, f)):
            image_id = f"{i:02d}_{k:05d}"
            qas = literal(r["qa"])
            w.rng.shuffle(qas)
            for j, qa in enumerate(qas):
                w.add(source="tallyqa", typ="count", image_id=image_id, data=img_bytes(r["image"]),
                      question=qa["question"], answer=str(qa["answer"]), qid=f"{image_id}_{j}")


def extra_textvqa(w: ExtraWriter, a):
    for i in range(a.textvqa_train_shards, 20):
        if w.full("textvqa"):
            break
        f = f"data/train-{i:05d}-of-00020.parquet"
        w.shards["textvqa"].append(f)
        for r in shard(TEXTVQA_REPO, f):
            picked = textvqa_answer(r)
            if picked is None:
                continue
            ans, answers = picked
            w.add(source="textvqa", typ="ocr", image_id=r["image_id"], data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def extra_clevr(w: ExtraWriter, a):
    for i in range(a.clevr_shards + 1, 15):              # +1: test가 쓰는 shard
        if w.full("clevr"):
            break
        f = f"shard_{i:05d}.parquet"
        w.shards["clevr"].append(f)
        rows = list(enumerate(shard(CLEVR_REPO, f)))
        w.rng.shuffle(rows)                              # 한 이미지의 문항이 연달아 있어 순서를 섞는다
        for k, r in rows:
            typ = clevr_type(r["question_type"], r["question"])
            if typ is None:
                continue
            w.add(source="clevr", typ=typ, image_id=Path(r["filename"]).stem, data=img_bytes(r["image"]),
                  question=r["question"], answer=r["answer"], qid=f"{i}_{k}")


EXTRA_SOURCES = {"gqa": extra_gqa, "vqav2": extra_vqav2, "tallyqa": extra_tallyqa,
                 "textvqa": extra_textvqa, "clevr": extra_clevr}


def build_extra(out: Path, a, hasher: ImageHasher):
    """새 이미지의 문항을 train.jsonl에 추가한다. 추가분은 train_extra.jsonl에도 따로 남긴다. val/test는 바꾸지 않는다."""
    print("\n#### 4단계: train 추가", flush=True)
    splits = {s: read_jsonl(out / f"{s}.jsonl") for s in ("train", "val", "test")}
    # 다시 실행할 때는 이전에 추가한 문항을 빼고 1단계 결과에서 새로 고른다.
    extra_path = out / "train_extra.jsonl"
    previous = {r["id"] for r in read_jsonl(extra_path)} if extra_path.exists() else set()
    splits["train"] = [r for r in splits["train"] if r["id"] not in previous]
    base_count = len(splits["train"])
    used_ids = collections.defaultdict(set)
    for rows in splits.values():
        for r in rows:
            used_ids[r["source"]].add(Path(r["image"]).stem)
    eval_images = sorted({r["image"] for s in ("val", "test") for r in splits[s]})
    print(f"val/test 이미지 {len(eval_images)}장 해시 계산 중...", flush=True)
    index = NearDuplicateIndex([hasher(rel) for rel in eval_images], a.max_distance)

    w = ExtraWriter(out, used_ids, index, random.Random(SEED))
    for name in a.sources:
        print(f"== {name}", flush=True)
        EXTRA_SOURCES[name](w, a)

    train = splits["train"] + w.rows
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(extra_path, w.rows)
    stats = {f"{s}/{t}": w.count[(s, t)] for (s, t) in sorted(EXTRA_CAPS) if s in a.sources}
    stats.update({
        "total": len(w.rows),
        "images": len({r["image"] for r in w.rows}),
        "train_before": base_count,
        "train_total": len(train),
        "train_images": len({r["image"] for r in train}),
        "skipped": dict(w.skipped),
        "shards": dict(w.shards),
    })
    (out / "extra_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    short = {k: (w.count[k], n) for k, n in EXTRA_CAPS.items() if k[0] in a.sources and w.count[k] < n}
    if short:
        print("목표에 못 미친 항목 (추가 수, 목표):", short)

    # stats.json의 train 개수를 최종 train.jsonl 기준으로 다시 계산
    stats_path = out / "stats.json"
    all_stats = json.loads(stats_path.read_text())
    all_stats = {k: v for k, v in all_stats.items() if not k.endswith("/train")}
    for key, n in collections.Counter(f"{r['source']}/{r['type']}/train" for r in train).items():
        all_stats[key] = n
    all_stats["train_added_by_extra"] = len(w.rows)
    stats_path.write_text(json.dumps(dict(sorted(all_stats.items())), indent=2))


# ============================================================================= 5단계: 최종 모델(D+)용 train 보강
# 테스트에서 반복된 약점(실사 공간 관계, OCR)만 보강한다. 학습 시간(D 1 epoch 약 9.6시간, 1만 문항당 약 1.75시간)과
# TextVQA train의 남은 이미지 수를 고려한 양이다.
PLUS_CAPS = {("gqa", "spatial"): 8000, ("textvqa", "ocr"): 6000}
PLUS_PER_IMAGE = {"gqa": 1, "textvqa": 1}
# GQA 공간 문항의 정답 종류별 상한. 기존 GQA 공간 문항은 yes/no 36%, 방향 양자택일 17%로
# "X 왼쪽에 무엇이 있나"처럼 대상을 찾아 이름을 답하는 문항이 적었다.
PLUS_SPATIAL_KINDS = {"object": 4800, "yesno": 2000, "direction": 1200}   # 60% / 25% / 15%
PLUS_OUTPUTS = ("train_plus.jsonl", "train_plus_added.jsonl", "plus_stats.json")


def build_plus(out: Path, a, hasher: ImageHasher):
    """1~4단계 결과(train/val/test)에 없는 새 이미지에서 문항을 골라 train_plus.jsonl을 만든다. 기존 jsonl은 바꾸지 않는다."""
    print("\n#### 5단계: D+용 train 보강 (train_plus.jsonl)", flush=True)
    assert sum(PLUS_SPATIAL_KINDS.values()) == PLUS_CAPS[("gqa", "spatial")]
    splits = {s: read_jsonl(out / f"{s}.jsonl") for s in ("train", "val", "test")}
    used_ids = collections.defaultdict(set)
    for rows in splits.values():
        for r in rows:
            used_ids[r["source"]].add(Path(r["image"]).stem)
    eval_images = sorted({r["image"] for s in ("val", "test") for r in splits[s]})
    print(f"val/test 이미지 {len(eval_images)}장 해시 계산 중...", flush=True)
    index = NearDuplicateIndex([hasher(rel) for rel in eval_images], a.max_distance)

    w = ExtraWriter(out, used_ids, index, random.Random(SEED), caps=PLUS_CAPS, per_image=PLUS_PER_IMAGE,
                    kind_caps={("gqa", "spatial"): PLUS_SPATIAL_KINDS})
    for name in sorted({s for s, _ in PLUS_CAPS}):
        print(f"== {name}", flush=True)
        EXTRA_SOURCES[name](w, a)

    # id가 기존 train과 겹치면 같은 문항을 두 번 넣은 것이므로 멈춘다 (새 이미지만 쓰므로 정상이면 0개).
    overlap = {r["id"] for r in splits["train"]} & {r["id"] for r in w.rows}
    if overlap:
        sys.exit(f"기존 train과 id가 겹치는 문항 {len(overlap)}개: {sorted(overlap)[:5]}")

    train = splits["train"] + w.rows
    write_jsonl(out / "train_plus.jsonl", train)
    write_jsonl(out / "train_plus_added.jsonl", w.rows)
    stats = {f"{s}/{t}": w.count[(s, t)] for (s, t) in sorted(PLUS_CAPS)}
    stats.update({
        "gqa/spatial_by_answer_kind": {k: w.kind_count[("gqa", "spatial", k)] for k in PLUS_SPATIAL_KINDS},
        "total": len(w.rows),
        "images": len({r["image"] for r in w.rows}),
        "train_before": len(splits["train"]),
        "train_plus_total": len(train),
        "train_plus_by_source_type": dict(sorted(collections.Counter(
            f"{r['source']}/{r['type']}" for r in train).items())),
        "skipped": dict(w.skipped),
        "shards": dict(w.shards),
    })
    (out / "plus_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    short = {k: (w.count[k], n) for k, n in PLUS_CAPS.items() if w.count[k] < n}
    short.update({("gqa", "spatial", k): (w.kind_count[("gqa", "spatial", k)], n)
                  for k, n in PLUS_SPATIAL_KINDS.items() if w.kind_count[("gqa", "spatial", k)] < n})
    if short:
        print("목표에 못 미친 항목 (추가 수, 목표):", short)


# ============================================================================= main
def main():
    ap = argparse.ArgumentParser(description="VQA train/val/test 데이터 다운로드·정리")
    ap.add_argument("--out", default="data/vqa")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(DEFAULT_STEPS),
                    help="실행할 단계 (항상 train → test → dedup → extra → plus 순서로 실행. plus는 직접 지정해야 실행)")
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 결과 jsonl을 덮어쓴다")
    ap.add_argument("--sources", nargs="+", choices=list(TRAIN_SOURCES), default=list(TRAIN_SOURCES))
    ap.add_argument("--cap", type=int, default=4000, help="train: 출처×유형별 최대 문항 수")
    ap.add_argument("--val-cap", type=int, default=400, help="val: 출처×유형별 최대 문항 수")
    ap.add_argument("--test-cap", type=int, default=200, help="test: 출처×유형별 최대 문항 수")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="자체 분할 출처의 val 비율")
    ap.add_argument("--max-distance", type=int, default=4, help="dHash 해밍 거리 이하면 같은 사진으로 판단")
    # train/val에 쓰는 shard 수. test는 그 다음 shard를 쓴다.
    ap.add_argument("--gqa-image-shards", type=int, default=3)      # 각 ~0.48 GB
    ap.add_argument("--vqav2-shards", type=int, default=10)         # 각 ~0.10 GB (test: +2개)
    ap.add_argument("--tallyqa-shards", type=int, default=2)        # 각 ~0.46 GB (test: +1개)
    ap.add_argument("--textvqa-train-shards", type=int, default=4)  # 각 ~0.30 GB
    ap.add_argument("--textvqa-val-shards", type=int, default=1)    # 각 ~0.31 GB (test: +1개)
    ap.add_argument("--clevr-shards", type=int, default=2)          # 각 ~0.02 GB (test: +1개)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 오래 걸리는 다운로드 전에, 기존 결과를 실수로 덮어쓰지 않는지 먼저 확인한다.
    if not a.overwrite:
        targets = (["train.jsonl", "val.jsonl"] if "train" in a.steps else []) + \
                  (["test.jsonl"] if "test" in a.steps else []) + \
                  (["train_extra.jsonl"] if "extra" in a.steps else []) + \
                  (list(PLUS_OUTPUTS) if "plus" in a.steps else [])
        existing = [str(out / f) for f in targets if (out / f).exists()]
        if existing:
            sys.exit(f"이미 있는 파일: {', '.join(existing)}\n"
                     f"새로 만들려면 빈 폴더를 --out으로 주거나 --overwrite를 붙이세요.")
    for f in (["train.jsonl", "val.jsonl"] if "train" not in a.steps else []) + \
             (["test.jsonl"] if "extra" in a.steps and "test" not in a.steps else []):
        if not (out / f).exists():
            sys.exit(f"{out / f}가 없습니다. 앞 단계를 먼저 실행하세요.")
    # plus는 4단계까지 끝난 train/val/test 위에 쌓는다. 앞 단계를 다시 만들면 plus도 다시 실행해야 한다.
    if "plus" in a.steps:
        made_by = {"train.jsonl": "train", "val.jsonl": "train", "test.jsonl": "test", "train_extra.jsonl": "extra"}
        missing = [str(out / f) for f, step in made_by.items() if step not in a.steps and not (out / f).exists()]
        if missing:
            sys.exit(f"plus 단계에 필요한 파일이 없습니다: {', '.join(missing)}. 1~4단계를 먼저 실행하세요.")
    elif any(s in a.steps for s in DEFAULT_STEPS) and (out / "train_plus.jsonl").exists():
        print("주의: 앞 단계 결과가 바뀌면 기존 train_plus.jsonl과 맞지 않습니다. "
              "--steps plus --overwrite로 다시 만드세요.", flush=True)
    # test는 1단계 train/val 기준으로 고른다. 4단계로 늘어난 train.jsonl로 다시 고르면 결과가 달라진다.
    if "test" in a.steps and "train" not in a.steps and (out / "train_extra.jsonl").exists():
        sys.exit("train.jsonl에 4단계 추가분이 들어 있어 test만 다시 만들 수 없습니다. train 단계부터 다시 실행하세요.")

    hasher = ImageHasher(out)
    if "train" in a.steps:
        build_train_val(out, a)
    if "test" in a.steps:
        build_test(out, a, hasher)
    if "dedup" in a.steps:
        dedup_val(out, a, hasher)
    if "extra" in a.steps:
        build_extra(out, a, hasher)
    if "plus" in a.steps:
        build_plus(out, a, hasher)
    print("\n완료:", out)


if __name__ == "__main__":
    main()
