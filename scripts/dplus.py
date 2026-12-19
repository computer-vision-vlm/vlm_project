"""D+용 새 이미지 선별. 기본 train·val·test를 모두 보호한다."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.fft import dctn
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

if __package__:
    from .vqa_images import dhash, img_bytes, is_jpeg
    from .vqa_rules import gqa_type, literal, textvqa_answer
    from .vqa_sources.count_train import collect_counts
else:
    from vqa_images import dhash, img_bytes, is_jpeg
    from vqa_rules import gqa_type, literal, textvqa_answer
    from vqa_sources.count_train import collect_counts

REPOS = {
    "gqa": ("lmms-lab/GQA", "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8"),
    "textvqa": ("lmms-lab/textvqa", "9c0699cd19768ac5ab97568f6b3cbac4c0062884"),
}
ADDITIONS = {("gqa", "spatial"): 5000, ("gqa", "attribute"): 3000, ("textvqa", "ocr"): 8000,
             ("tallyqa", "count"): 2000, ("vqav2", "count"): 2000}


def fingerprints(image):
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(gray, dtype=float), type=2)[:8, :8]
    phash = int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")
    return dhash(image), phash


def distances(values, query):
    bits = values ^ np.uint64(query)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(bits)
    return np.unpackbits(bits.view(np.uint8)).reshape(-1, 64).sum(1)


def similar(d, p, max_distance):
    return (d <= max_distance) | (p <= 6) | ((d <= 10) & (p <= 10))


class PlusWriter:
    def __init__(self, out, splits, goals, max_distance):
        self.out = out
        self.goals = goals
        self.max_distance = max_distance
        self.rows = []
        self.count = Counter()
        self.skipped = Counter()
        self.shards = defaultdict(list)
        refs = [r for rows in splits.values() for r in rows]
        self.paths = {r["image"] for r in refs}
        self.ids = {r["id"] for r in refs}
        self.coco_ids = {int(Path(r["image"]).stem) for r in refs
                         if r["source"] == "vqav2" and Path(r["image"]).stem.isdecimal()}
        capacity = len(self.paths) + sum(goals.values())
        self.d = np.empty(capacity, np.uint64)
        self.p = np.empty(capacity, np.uint64)
        self.size = 0
        # 평가 사진을 앞쪽에 두어 더 넓은 거리로 한 번 더 검사한다.
        holdouts = {r["image"] for split in ("val", "test") for r in splits[split]}
        self.holdout_size = len(holdouts)
        for rel in sorted(holdouts) + sorted(self.paths - holdouts):
            with Image.open(out / rel) as im:
                self.register(*fingerprints(im.convert("RGB")))

    def register(self, d, p):
        self.d[self.size], self.p[self.size] = d, p
        self.size += 1

    def full(self, key):
        return self.count[key] >= self.goals.get(key, 0)

    def add(self, source, typ, image_id, qid, question, answer, answers, data):
        key = (source, typ)
        rel = f"images/{source}/{image_id}.jpg"
        item_id = f"{source}_{qid}"
        if self.full(key) or rel in self.paths or item_id in self.ids:
            return False
        path = self.out / rel
        if not is_jpeg(data):
            with Image.open(BytesIO(data)) as image:
                buf = BytesIO()
                image.convert("RGB").save(buf, "JPEG", quality=92)
                data = buf.getvalue()
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"기존 이미지 파일과 원본 불일치: {rel}")
        with Image.open(BytesIO(data)) as im:
            d, p = fingerprints(im.convert("RGB"))
        dd = distances(self.d[:self.size], d)
        pp = distances(self.p[:self.size], p)
        hd, hp = dd[:self.holdout_size], pp[:self.holdout_size]
        wide_holdout_match = (hp <= 8) | ((hd <= 12) & (hp <= 12))
        if wide_holdout_match.any() or similar(dd, pp, self.max_distance).any():
            self.skipped[source] += 1
            return False
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                staged.write_bytes(data)
                staged.replace(path)
        self.paths.add(rel)
        self.ids.add(item_id)
        self.register(d, p)
        self.rows.append(dict(id=item_id, image=rel, question=question.strip(), answer=str(answer).strip().lower(),
                              answers=answers, type=typ, source=source, split="train"))
        self.count[key] += 1
        if self.count[key] % 1000 == 0:
            print(source, typ, self.count[key], flush=True)
        return True


def shard(writer, source, name, columns=None):
    repo, rev = REPOS[source]
    writer.shards[source].append(name)
    print(name, flush=True)
    path = hf_hub_download(repo, name, repo_type="dataset", revision=rev)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
        yield from batch.to_pylist()


def collect_gqa(w):
    groups = defaultdict(list)
    cols = ["types", "imageId", "question", "answer", "id"]
    for r in shard(w, "gqa", "train_balanced_instructions/train-00000-of-00001.parquet", cols):
        if literal(r["types"])["structural"] != "query" or r["answer"].lower() in ("yes", "no"):
            continue
        typ = gqa_type(r)
        if typ:
            groups[r["imageId"]].append((typ, r["id"], r["question"], r["answer"]))
    keys = [("gqa", "spatial"), ("gqa", "attribute")]
    rng = random.Random(0)
    for i in range(21):
        for r in shard(w, "gqa", f"train_balanced_images/train-{i:05d}-of-00021.parquet"):
            if all(w.full(k) for k in keys):
                return
            opts = groups.get(r["id"], [])
            rng.shuffle(opts)
            if f"images/gqa/{r['id']}.jpg" in w.paths:
                continue
            # 공간 질의가 드물어 한 사진에 두 유형이 있으면 공간을 먼저 고른다.
            for typ, qid, q, a in sorted(opts, key=lambda x: x[0] != "spatial"):
                if w.add("gqa", typ, r["id"], qid, q, a, None, img_bytes(r["image"])):
                    break


def collect_ocr(w):
    for i in range(20):
        for r in shard(w, "textvqa", f"data/train-{i:05d}-of-00020.parquet"):
            if w.full(("textvqa", "ocr")):
                return
            picked = textvqa_answer(r)
            if picked:
                a, answers = picked
                w.add("textvqa", "ocr", r["image_id"], r["question_id"], r["question"], a, answers, img_bytes(r["image"]))


def build(out, args, splits):
    existing = Counter((r["source"], r["type"]) for r in splits["train"])
    goals = {key: n if args.cap is None else min(n, max(0, args.cap - existing[key]))
             for key, n in ADDITIONS.items() if key[0] in args.sources}
    w = PlusWriter(out, splits, goals, args.max_distance)
    if any(not w.full(k) for k in goals if k[0] == "gqa"):
        collect_gqa(w)
    if not w.full(("textvqa", "ocr")):
        collect_ocr(w)
    annotations = {}
    # VQAv2 후보 풀이 더 작으므로 먼저 선별한다. 두 출처는 COCO 이미지 ID를 공유한다.
    for source in ("vqav2", "tallyqa"):
        goal = goals.get((source, "count"), 0)
        if goal:
            large = goal * (250 if source == "vqav2" else 950) // 2000
            collect_counts(w, source, args.count_cache, {"5-9": goal - large, "10+": large}, annotations)
    if any(w.count[k] != n for k, n in goals.items()):
        raise ValueError(f"D+ 수량 미달 {w.count} / {goals}")
    stats = dict(total=len(w.rows), images=len({r["image"] for r in w.rows}), train_before=len(splits["train"]),
                 train_plus_total=len(splits["train"]) + len(w.rows),
                 added_by_source_type={f"{s}/{t}": n for (s, t), n in w.count.items()},
                 fingerprints_rejected=dict(w.skipped), shards=dict(w.shards), hf_revisions=REPOS,
                 count_annotation_sha256=annotations,
                 base_sha256={s: sha256((out / f"{s}.jsonl").read_bytes()).hexdigest() for s in splits})
    return w.rows, stats
