"""VQA 문항 선별, 학습 보강 및 검증·테스트 이미지 중복 검사."""
from __future__ import annotations

import argparse
import collections
import io
import json
import random
import sys
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
from PIL import Image

# 파일 직접 실행과 python -m scripts.download_data 실행을 모두 지원한다.
if __package__:
    from .vqa_images import ImageHasher, NearDuplicateIndex, dhash, image_ids_by_source, image_index, write_jpeg
    from .vqa_sources import SOURCES
else:
    from vqa_images import ImageHasher, NearDuplicateIndex, dhash, image_ids_by_source, image_index, write_jpeg
    from vqa_sources import SOURCES

SEED = 0
TYPES = ("count", "attribute", "spatial", "ocr")
STEPS = ("train", "test", "dedup", "plus")

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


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
            keys = (("training_shards", "skipped_training_images") if other == "train"
                    else ("val_removed_as_train_duplicate",))
            stats.update({key: previous[key] for key in keys if key in previous})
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
        limit = min(self.cap, SOURCES[source].TRAIN_TARGETS[typ]) if split == "train" else self.val_cap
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

def build_train_val(out: Path, a, splits=("train", "val")):
    print("\n#### 1단계: train / val", flush=True)
    w = TrainValWriter(out, min(a.cap, 4000) if a.cap is not None else 4000, a.val_cap, random.Random(SEED), splits)
    for name in a.sources:
        print(f"== {name}", flush=True)
        SOURCES[name].read_train_val(w, a)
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
        SOURCES[name].read_test(w, a, rng)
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


# 이미지 하나에서 유형별로 고를 최대 문항 수. 문항보다 서로 다른 이미지 수를 늘리는 것이 목적이다.
TRAIN_PER_IMAGE = {"gqa": 1, "vqav2": 1, "textvqa": 2, "tallyqa": 1, "clevr": 1}


class TrainingPoolWriter:
    """기존 train/val/test와 겹치지 않는 새 이미지에서만 train 문항을 추가한다."""

    def __init__(self, out: Path, used_ids: dict[str, set], index: NearDuplicateIndex, rng: random.Random,
                 caps: dict, per_image: dict | None = None, kind_caps: dict | None = None):
        self.out = out
        self.caps = caps                  # (source, type) → 목표 문항 수
        self.per_image_cap = TRAIN_PER_IMAGE if per_image is None else per_image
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


def augmentation_exclusions(splits, hasher, max_distance):
    """보강 후보를 검사할 때 ID는 세 분할에서, 내용 해시는 val/test에서 가져온다."""
    print("val/test 이미지 해시 계산 중...", flush=True)
    used_ids = image_ids_by_source(splits)
    index = image_index(chain(splits["val"], splits["test"]), hasher, max_distance)
    return used_ids, index


def finish_training_split(out, args, hasher):
    """평가 이미지를 예약한 뒤 출처별 최종 목표까지 학습 문항을 채운다."""
    splits = {name: read_jsonl(out / f"{name}.jsonl") for name in ("train", "val", "test")}
    goals = {(source, typ): min(n, args.cap) if args.cap is not None else n
             for source in args.sources for typ, n in SOURCES[source].TRAIN_TARGETS.items()}
    used_ids = image_ids_by_source(splits)
    index = image_index(chain(splits["val"], splits["test"]), hasher, args.max_distance)
    writer = TrainingPoolWriter(out, used_ids, index, random.Random(SEED), caps=goals)
    train = splits["train"]
    writer.count.update((row["source"], row["type"]) for row in train)
    for source in args.sources:
        if not writer.full(source):
            SOURCES[source].read_training_pool(writer, args)
    train.extend(writer.rows)
    write_jsonl(out / "train.jsonl", train)
    stats_path = out / "stats.json"
    stats = json.loads(stats_path.read_text())
    for (source, typ), n in goals.items():
        count = writer.count[source, typ]
        stats[f"{source}/{typ}/train"] = count
        if count < n:
            print(f"{source}/{typ}: 조건에 맞는 학습 문항 {count:,}개 (목표 {n:,}개)")
    stats["training_shards"] = dict(writer.shards)
    stats["skipped_training_images"] = dict(writer.skipped)
    stats["images"] = len({r["image"] for r in chain(train, splits["val"])})
    stats_path.write_text(json.dumps(dict(sorted(stats.items())), indent=2))


# ============================================================================= D+ 학습: 최종 모델(D+)용 train 보강
# 테스트에서 반복된 약점(실사 공간 관계, OCR)만 보강한다. 학습 시간(D 1 epoch 약 9.6시간, 1만 문항당 약 1.75시간)과
# TextVQA train의 남은 이미지 수를 고려한 양이다.
PLUS_PER_IMAGE = {"gqa": 1, "textvqa": 1}
# GQA 공간 문항의 정답 종류별 상한. 기존 GQA 공간 문항은 yes/no 36%, 방향 양자택일 17%로
# "X 왼쪽에 무엇이 있나"처럼 대상을 찾아 이름을 답하는 문항이 적었다.
PLUS_SPATIAL_KINDS = {"object": 4800, "yesno": 2000, "direction": 1200}   # 60% / 25% / 15%
PLUS_OUTPUTS = ("train_plus.jsonl", "train_plus_added.jsonl", "plus_stats.json")


def build_plus(out: Path, a, hasher: ImageHasher):
    """기존 학습·평가 데이터(train/val/test)에 없는 새 이미지에서 문항을 골라 train_plus.jsonl을 만든다. 기존 jsonl은 바꾸지 않는다."""
    print("\n#### D+ 학습: D+용 train 보강 (train_plus.jsonl)", flush=True)
    splits = {s: read_jsonl(out / f"{s}.jsonl") for s in ("train", "val", "test")}
    used_ids, index = augmentation_exclusions(splits, hasher, a.max_distance)

    caps = {(source, typ): min(n, a.cap) if a.cap is not None else n
            for source in a.sources for typ, n in getattr(SOURCES[source], "DPLUS_TARGETS", {}).items()}
    kinds = PLUS_SPATIAL_KINDS if "gqa" in a.sources else {}
    w = TrainingPoolWriter(out, used_ids, index, random.Random(SEED), caps=caps, per_image=PLUS_PER_IMAGE,
                    kind_caps={("gqa", "spatial"): kinds})
    w.count.update((row["source"], row["type"]) for row in splits["train"])
    for name in sorted({s for s, _ in caps}):
        if w.full(name):
            continue
        print(f"== {name}", flush=True)
        SOURCES[name].read_training_pool(w, a)

    # id가 기존 train과 겹치면 같은 문항을 두 번 넣은 것이므로 멈춘다 (새 이미지만 쓰므로 정상이면 0개).
    overlap = {r["id"] for r in splits["train"]} & {r["id"] for r in w.rows}
    if overlap:
        sys.exit(f"기존 train과 id가 겹치는 문항 {len(overlap)}개: {sorted(overlap)[:5]}")

    train = splits["train"] + w.rows
    write_jsonl(out / "train_plus.jsonl", train)
    write_jsonl(out / "train_plus_added.jsonl", w.rows)
    added = collections.Counter((r["source"], r["type"]) for r in w.rows)
    stats = {f"{s}/{t}": added[(s, t)] for (s, t) in sorted(caps)}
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
                  for k, n in kinds.items() if a.cap is None and w.kind_count[("gqa", "spatial", k)] < n})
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
        ap.set_defaults(split=split, steps=(), cap=None, val_cap=0, gqa_image_shards=0,
                        textvqa_train_shards=0, textvqa_val_shards=0)
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 결과 jsonl을 덮어쓴다")
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    if split != "val":
        ap.add_argument("--cap", type=int, help="최종 train의 출처×유형별 상한. 생략하면 출처 파일의 목표 수량을 사용한다")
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
    args = ap.parse_args()
    if args.cap is not None and args.cap < 0:
        ap.error("--cap은 0 이상의 정수여야 합니다.")
    return args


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
        finish_training_split(work, args, hasher)
        manifests = ["train.jsonl"]
        reports = []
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
        targets.append("train.jsonl")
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
        if "test" not in a.steps:
            required.append("test.jsonl")
    for name in required:
        if not (out / name).exists():
            sys.exit(f"{out / name}가 없습니다. 앞 단계를 먼저 실행하세요.")


def write_source_manifests(out, names):
    """완성된 JSONL의 행 순서를 유지해 출처별로 나눈다. 비어 있는 출처도 빈 파일로 갱신한다."""
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        for name in names:
            with ExitStack() as stack:
                files = {}
                for source in SOURCES:
                    folder = work / source
                    folder.mkdir(exist_ok=True)
                    files[source] = stack.enter_context((folder / name).open("wb"))
                with (out / name).open("rb") as rows:
                    for line in rows:
                        files[json.loads(line)["source"]].write(line)
        for source in SOURCES:
            folder = out / "by_source" / source
            folder.mkdir(parents=True, exist_ok=True)
            for name in names:
                (work / source / name).replace(folder / name)


def main(split=None):
    args = parse_args(split)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".download.lock"):
        check_step_files(out, args)
        if args.split == "val":
            build_train_val(out, args, splits=("val",))
            names = ["val.jsonl"]
        elif args.split == "train" or "train" in args.steps:
            build_training(out, args)
            names = ["train.jsonl", "train_plus.jsonl"]
            if not args.split:
                names.append("val.jsonl")
                if "test" in args.steps:
                    names.append("test.jsonl")
        else:
            names = []
            hasher = ImageHasher(out)
            train_file = "train_plus.jsonl" if (out / "train_plus.jsonl").exists() else "train.jsonl"
            if "test" in args.steps:
                build_test(out, args, hasher, train_file=train_file)
                names.append("test.jsonl")
            if "dedup" in args.steps:
                dedup_val(out, args, hasher, train_file=train_file)
                names.append("val.jsonl")
            if "plus" in args.steps:
                build_plus(out, args, hasher)
                names.append("train_plus.jsonl")
        write_source_manifests(out, names)
    print("\n완료:", out)


if __name__ == "__main__":
    main()
