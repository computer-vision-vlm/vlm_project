"""VQA 문항 선별, 학습 보강 및 검증·테스트 이미지 중복 검사."""
from __future__ import annotations

import argparse
import collections
import io
import json
import random
import sys
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from filelock import FileLock
from huggingface_hub import hf_hub_download
from PIL import Image

# 파일 직접 실행과 python -m scripts.download_data 실행을 모두 지원한다.
if __package__:
    from .vqa_images import ImageHasher, NearDuplicateIndex, dhash, image_ids_by_source, image_index, img_bytes, write_jpeg
    from .vqa_rules import clevr_type, gqa_type, literal, spatial_answer_kind, split_by_hash, textvqa_answer, vqav2_type
else:
    from vqa_images import ImageHasher, NearDuplicateIndex, dhash, image_ids_by_source, image_index, img_bytes, write_jpeg
    from vqa_rules import clevr_type, gqa_type, literal, spatial_answer_kind, split_by_hash, textvqa_answer, vqav2_type

SEED = 0
TYPES = ("count", "attribute", "spatial", "ocr")
STEPS = ("train", "test", "dedup", "plus")

GQA_REPO = "lmms-lab/GQA"
VQAV2_REPO = "lmms-lab/VQAv2"
TALLYQA_REPO = "vikhyatk/tallyqa-test"
TEXTVQA_REPO = "lmms-lab/textvqa"
CLEVR_REPO = "kevinnejad/clevr_val"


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


def gqa_questions_by_image(q_file: str) -> dict[str, list]:
    by_image: dict[str, list] = collections.defaultdict(list)
    for r in shard(GQA_REPO, q_file):
        typ = gqa_type(r)
        if typ is not None:
            by_image[r["imageId"]].append((typ, r))
    return by_image


# ============================================================================= 1단계: train / val
def merge_other_split_stats(out, split, stats, images):
    """분할 하나만 생성했을 때는 다른 JSONL의 개수와 보강·중복 제거 이력도 보존한다."""
    other = "val" if split == "train" else "train"
    manifest = out / f"{other}.jsonl"
    if manifest.exists():
        other_rows = read_jsonl(manifest)
        stats.update(collections.Counter(f"{r['source']}/{r['type']}/{other}" for r in other_rows))
        stats["images"] = len(images.union(r["image"] for r in other_rows))

        stats_path = out / "stats.json"
        if stats_path.exists():
            previous = json.loads(stats_path.read_text())
            key = "train_added_by_extra" if other == "train" else "val_removed_as_train_duplicate"
            if key in previous:
                stats[key] = previous[key]
    return dict(sorted(stats.items()))


class TrainValWriter:
    def __init__(self, out: Path, cap: int, val_cap: int, rng: random.Random, splits=("train", "val")):
        self.out = out
        self.cap, self.val_cap = cap, val_cap
        self.rng = rng
        self.rows: dict[str, list] = {split: [] for split in splits}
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
        if not path.exists():
            write_jpeg(path, data)
        self.saved_images.add(rel)
        return rel

    def add(self, *, source, typ, split, image_id, data, question, answer, answers=None, qid=None) -> bool:
        answer = str(answer).strip().lower()
        if split not in self.rows or not answer or self.full(source, typ, split):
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
        if len(self.rows) == 1:
            stats = merge_other_split_stats(self.out, next(iter(self.rows)), stats, self.saved_images)
        (self.out / "stats.json").write_text(json.dumps(stats, indent=2))
        return stats

def train_gqa(w: TrainValWriter, a):
    """프로젝트 분할은 val_balanced → train, testdev → val. 이미지당 유형별 최대 2문항."""
    plan = {
        "train": ("val_balanced_instructions/val-00000-of-00001.parquet",
                  [f"val_balanced_images/val-{i:05d}-of-00003.parquet" for i in range(a.gqa_image_shards)]),
        "val": ("testdev_balanced_instructions/testdev-00000-of-00001.parquet",
                ["testdev_balanced_images/testdev-00000-of-00001.parquet"]),
    }
    for split in w.rows:
        q_file, img_files = plan[split]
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
        if split not in w.rows:
            continue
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


def build_train_val(out: Path, a, splits=("train", "val")):
    print("\n#### 1단계: train / val", flush=True)
    w = TrainValWriter(out, a.cap, a.val_cap, random.Random(SEED), splits)
    for name in a.sources:
        print(f"== {name}", flush=True)
        TRAIN_SOURCES[name](w, a)
    stats = w.flush()
    print(json.dumps(stats, indent=2))
    totals = " ".join(f"{split}={len(rows)}" for split, rows in w.rows.items())
    print(f"{totals} images={len(w.saved_images)} -> {out}")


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
        write_jpeg(self.out / rel, data, image)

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


def build_test(out: Path, a, hasher: ImageHasher, train_file="train.jsonl"):
    print("\n#### 2단계: test", flush=True)
    splits = {"train": read_jsonl(out / train_file), "val": read_jsonl(out / "val.jsonl")}
    used_ids = image_ids_by_source(splits)
    print("train/val 이미지 해시 계산 중...", flush=True)
    index = image_index(chain(splits["train"], splits["val"]), hasher, a.max_distance)

    w = TestWriter(out, a.test_cap, used_ids, index)
    rng = random.Random(SEED)
    for name in a.sources:
        print(f"== {name}", flush=True)
        TEST_SOURCES[name](w, a, rng)
    stats = w.flush(SEED)
    print(json.dumps(stats, indent=2))


# ============================================================================= 3단계: val 중복 제거
def dedup_val(out: Path, a, hasher: ImageHasher, train_file="train.jsonl"):
    """val 중 train과 같은 사진을 쓰는 문항을 뺀다. 여러 번 실행해도 결과가 같다."""
    print("\n#### 3단계: val 중복 제거", flush=True)
    train, val = read_jsonl(out / train_file), read_jsonl(out / "val.jsonl")
    train_index = image_index(train, hasher, a.max_distance)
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


# ============================================================================= 1단계: train 보강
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
                write_jpeg(path, data, image)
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


# 추가 문항은 기본 문항과 평가 분할이 쓰지 않은 shard에서만 고른다. 정해진 순서로 shard를 읽다가 목표 수를 채우면 멈춘다.
def extra_gqa(w: ExtraWriter, a):
    """GQA train_balanced (기본 문항과 평가 분할은 val_balanced·testdev만 사용)."""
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


def augmentation_exclusions(splits, hasher, max_distance):
    """보강 후보를 검사할 때 ID는 세 분할에서, 내용 해시는 val/test에서 가져온다."""
    print("val/test 이미지 해시 계산 중...", flush=True)
    used_ids = image_ids_by_source(splits)
    index = image_index(chain(splits["val"], splits["test"]), hasher, max_distance)
    return used_ids, index


def build_extra(out: Path, a, hasher: ImageHasher):
    """새 이미지의 문항을 train.jsonl에 추가한다. 추가분은 train_extra.jsonl에도 따로 남긴다. val/test는 바꾸지 않는다."""
    print("\n#### 1단계: train 보강", flush=True)
    splits = {s: read_jsonl(out / f"{s}.jsonl") for s in ("train", "val", "test")}
    # 임시 폴더의 기본 학습 문항에 새 문항을 한 번만 더한다.
    extra_path = out / "train_extra.jsonl"
    base_count = len(splits["train"])
    used_ids, index = augmentation_exclusions(splits, hasher, a.max_distance)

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


# ============================================================================= D+ 학습: 최종 모델(D+)용 train 보강
# 테스트에서 반복된 약점(실사 공간 관계, OCR)만 보강한다. 학습 시간(D 1 epoch 약 9.6시간, 1만 문항당 약 1.75시간)과
# TextVQA train의 남은 이미지 수를 고려한 양이다.
PLUS_CAPS = {("gqa", "spatial"): 8000, ("textvqa", "ocr"): 6000}
PLUS_PER_IMAGE = {"gqa": 1, "textvqa": 1}
# GQA 공간 문항의 정답 종류별 상한. 기존 GQA 공간 문항은 yes/no 36%, 방향 양자택일 17%로
# "X 왼쪽에 무엇이 있나"처럼 대상을 찾아 이름을 답하는 문항이 적었다.
PLUS_SPATIAL_KINDS = {"object": 4800, "yesno": 2000, "direction": 1200}   # 60% / 25% / 15%
PLUS_OUTPUTS = ("train_plus.jsonl", "train_plus_added.jsonl", "plus_stats.json")


def build_plus(out: Path, a, hasher: ImageHasher):
    """기존 학습·평가 데이터(train/val/test)에 없는 새 이미지에서 문항을 골라 train_plus.jsonl을 만든다. 기존 jsonl은 바꾸지 않는다."""
    print("\n#### D+ 학습: D+용 train 보강 (train_plus.jsonl)", flush=True)
    assert sum(PLUS_SPATIAL_KINDS.values()) == PLUS_CAPS[("gqa", "spatial")]
    splits = {s: read_jsonl(out / f"{s}.jsonl") for s in ("train", "val", "test")}
    used_ids, index = augmentation_exclusions(splits, hasher, a.max_distance)

    caps = {key: n for key, n in PLUS_CAPS.items() if key[0] in a.sources}
    kinds = PLUS_SPATIAL_KINDS if "gqa" in a.sources else {}
    w = ExtraWriter(out, used_ids, index, random.Random(SEED), caps=caps, per_image=PLUS_PER_IMAGE,
                    kind_caps={("gqa", "spatial"): kinds})
    for name in sorted({s for s, _ in caps}):
        print(f"== {name}", flush=True)
        EXTRA_SOURCES[name](w, a)

    # id가 기존 train과 겹치면 같은 문항을 두 번 넣은 것이므로 멈춘다 (새 이미지만 쓰므로 정상이면 0개).
    overlap = {r["id"] for r in splits["train"]} & {r["id"] for r in w.rows}
    if overlap:
        sys.exit(f"기존 train과 id가 겹치는 문항 {len(overlap)}개: {sorted(overlap)[:5]}")

    train = splits["train"] + w.rows
    write_jsonl(out / "train_plus.jsonl", train)
    write_jsonl(out / "train_plus_added.jsonl", w.rows)
    stats = {f"{s}/{t}": w.count[(s, t)] for (s, t) in sorted(caps)}
    stats.update({
        "gqa/spatial_by_answer_kind": {k: w.kind_count[("gqa", "spatial", k)] for k in kinds},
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
    short = {k: (w.count[k], n) for k, n in caps.items() if w.count[k] < n}
    short.update({("gqa", "spatial", k): (w.kind_count[("gqa", "spatial", k)], n)
                  for k, n in kinds.items() if w.kind_count[("gqa", "spatial", k)] < n})
    if short:
        print("목표에 못 미친 항목 (추가 수, 목표):", short)


# ============================================================================= main
def parse_args(split=None):
    ap = argparse.ArgumentParser(description="VQA train/val/test 데이터 다운로드·정리")
    ap.add_argument("--out", default="data/vqa")
    if split is None:
        mode = ap.add_mutually_exclusive_group()
        mode.add_argument("--split", choices=("train", "val"), help="1단계에서 지정한 분할만 저장")
        mode.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS,
                          help="실행할 단계. 기본 순서는 train(보강 포함), test, dedup")
    else:
        ap.description = f"VQA {split} 분할 다운로드"
        ap.set_defaults(split=split, steps=(), cap=0, val_cap=0, gqa_image_shards=0,
                        textvqa_train_shards=0, textvqa_val_shards=0)
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 결과 jsonl을 덮어쓴다")
    ap.add_argument("--sources", nargs="+", choices=list(TRAIN_SOURCES), default=list(TRAIN_SOURCES))
    if split != "val":
        ap.add_argument("--cap", type=int, default=4000, help="train: 출처×유형별 최대 문항 수")
    ap.add_argument("--val-cap", type=int, default=400, help="val: 출처×유형별 최대 문항 수")
    if split != "val":
        ap.add_argument("--test-cap", type=int, default=200, help="test: 출처×유형별 최대 문항 수")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="자체 분할 출처의 val 비율")
    if split != "val":
        ap.add_argument("--max-distance", type=int, default=4, help="dHash 해밍 거리 이하면 같은 사진으로 판단")
    # train/val에 쓰는 shard 수. test는 그 다음 shard를 쓴다.
    if split != "val":
        ap.add_argument("--gqa-image-shards", type=int, default=3)      # 각 ~0.48 GB
    ap.add_argument("--vqav2-shards", type=int, default=10)         # 각 ~0.10 GB (test: +2개)
    ap.add_argument("--tallyqa-shards", type=int, default=2)        # 각 ~0.46 GB (test: +1개)
    if split != "val":
        ap.add_argument("--textvqa-train-shards", type=int, default=4)  # 각 ~0.30 GB
    ap.add_argument("--textvqa-val-shards", type=int, default=1)    # 각 ~0.31 GB (test: +1개)
    ap.add_argument("--clevr-shards", type=int, default=2)          # 각 ~0.02 GB (test: +1개)
    return ap.parse_args()


def publish_training(work, out, manifests, reports):
    """완성된 분할이 참조하는 이미지와 결과 파일만 공개한다."""
    paths = {row["image"] for name in manifests for row in read_jsonl(work / name)}
    for rel in paths:
        target = out / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            (work / rel).replace(target)
    for name in [*manifests, *reports, "stats.json"]:
        (work / name).replace(out / name)


def include_existing_holdouts(work, out, names):
    """개별 실행에서 보존할 검증·테스트 이미지도 보강 후보에서 제외한다."""
    for name in names:
        manifest = out / name
        if not manifest.exists():
            continue
        rows = read_jsonl(work / name)
        seen = {r["image"] for r in rows}
        for row in read_jsonl(manifest):
            rel = row["image"]
            if rel in seen:
                continue
            image = work / rel
            if not image.exists():
                image.parent.mkdir(parents=True, exist_ok=True)
                image.hardlink_to(out / rel)
            rows.append(row)
            seen.add(rel)
        write_jsonl(work / name, rows)


def build_training(out, args):
    """검증·테스트 사진을 먼저 확보한 뒤 기본 문항과 보강 문항을 함께 저장한다."""
    train_only = args.split == "train"
    save_test = not train_only and "test" in args.steps
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        build_train_val(work, args)
        hasher = ImageHasher(work)
        build_test(work, args, hasher)

        protected = []
        if train_only:
            protected.append("val.jsonl")
        if not save_test:
            protected.append("test.jsonl")
        include_existing_holdouts(work, out, protected)
        dedup_val(work, args, hasher)
        build_extra(work, args, hasher)
        manifests = ["train.jsonl", "train_extra.jsonl"]
        reports = ["extra_stats.json"]
        build_plus(work, args, hasher)
        manifests.extend(("train_plus.jsonl", "train_plus_added.jsonl"))
        reports.append("plus_stats.json")
        if train_only:
            stats = json.loads((work / "stats.json").read_text())
            stats = {key: n for key, n in stats.items()
                     if not key.endswith("/val") and key != "val_removed_as_train_duplicate"}
            train_images = {r["image"] for r in read_jsonl(work / "train.jsonl")}
            stats["images"] = len(train_images)
            stats = merge_other_split_stats(out, "train", stats, train_images)
            (work / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2))
        else:
            manifests.append("val.jsonl")
        if save_test:
            manifests.append("test.jsonl")
            reports.append("test_stats.json")
        publish_training(work, out, manifests, reports)


def check_step_files(out, a):
    targets = []
    if a.split == "val":
        targets.append("val.jsonl")
    elif a.split == "train" or "train" in a.steps:
        targets.extend(("train.jsonl", "train_extra.jsonl", "extra_stats.json"))
        if not a.split:
            targets.append("val.jsonl")
    if not a.split and "test" in a.steps:
        targets.extend(("test.jsonl", "test_stats.json"))
    if a.split == "train" or (not a.split and ("train" in a.steps or "plus" in a.steps)):
        targets.extend(PLUS_OUTPUTS)
    existing = [str(out / name) for name in targets if (out / name).exists()]
    if existing and not a.overwrite:
        sys.exit(f"이미 있는 파일: {', '.join(existing)}\n빈 --out 폴더를 사용하거나 --overwrite를 지정하세요.")
    if a.split or "train" in a.steps:
        return
    required = ["train.jsonl", "val.jsonl"]
    if "plus" in a.steps:
        required.append("train_extra.jsonl")
        if "test" not in a.steps:
            required.append("test.jsonl")
    for name in required:
        if not (out / name).exists():
            sys.exit(f"{out / name}가 없습니다. 앞 단계를 먼저 실행하세요.")


def main(split=None):
    args = parse_args(split)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".download.lock"):
        check_step_files(out, args)
        if args.split == "val":
            build_train_val(out, args, splits=("val",))
        elif args.split == "train" or "train" in args.steps:
            build_training(out, args)
        else:
            hasher = ImageHasher(out)
            train_file = "train_plus.jsonl" if (out / "train_plus.jsonl").exists() else "train.jsonl"
            if "test" in args.steps:
                build_test(out, args, hasher, train_file=train_file)
            if "dedup" in args.steps:
                dedup_val(out, args, hasher, train_file=train_file)
            if "plus" in args.steps:
                build_plus(out, args, hasher)
    print("\n완료:", out)


if __name__ == "__main__":
    main()
