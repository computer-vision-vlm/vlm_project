"""저장된 D+ 이미지와 분할을 다시 읽어 일치·유사 이미지 쌍을 집계한다."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .dplus import ADDITIONS, distances, fingerprints
    from .vqa_sources.count_train import visual_count
else:
    from dplus import ADDITIONS, distances, fingerprints
    from vqa_sources.count_train import visual_count


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def fingerprint_file(root, rel):
    data = (root / rel).read_bytes()
    with Image.open(BytesIO(data)) as im:
        rgb = im.convert("RGB")
        pixel_digest = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        d, p = fingerprints(rgb)
    return rel, (sha256(data).hexdigest(), pixel_digest, d, p)


def compare(left, right, digests, within=False, review=False):
    right = sorted(right)
    byte_hash, pixels, ds, ps = zip(*(digests[k] for k in right))
    byte_counts, pixel_counts = Counter(byte_hash), Counter(pixels)
    ds, ps = np.asarray(ds, dtype=np.uint64), np.asarray(ps, dtype=np.uint64)
    totals = dict(same_bytes=0, same_pixels=0, dhash_le4=0, phash_le6=0, both_le10=0, similar_pairs=0)
    examples = []
    borderline = []
    for i, path in enumerate(sorted(left)):
        file_hash, pix_hash, d, p = digests[path]
        totals["same_bytes"] += byte_counts[file_hash] - int(within)
        totals["same_pixels"] += pixel_counts[pix_hash] - int(within)
        stop = i if within else len(right)
        dd, pp = distances(ds[:stop], d), distances(ps[:stop], p)
        dmatch, pmatch, both = dd <= 4, pp <= 6, (dd <= 10) & (pp <= 10)
        matches = np.flatnonzero(dmatch | pmatch | both)
        if review:
            wider = ((dd <= 12) & (pp <= 12)) | (pp <= 8)
            for j in np.flatnonzero(wider & ~(dmatch | pmatch | both)):
                borderline.append([path, right[j], int(dd[j]), int(pp[j])])
        totals["dhash_le4"] += int(dmatch.sum())
        totals["phash_le6"] += int(pmatch.sum())
        totals["both_le10"] += int(both.sum())
        totals["similar_pairs"] += len(matches)
        for j in matches[:max(0, 5 - len(examples))]:
            examples.append([path, right[j], int(dd[j]), int(pp[j])])
    if within:
        totals["same_bytes"] //= 2
        totals["same_pixels"] //= 2
    result = {**totals, "examples": examples}
    if review:
        result["wider_candidates"] = borderline
    return result


def audit(root):
    names = {"train": "train", "val": "val", "test": "test", "added": "train_plus_added", "plus": "train_plus"}
    files = {key: root / f"{stem}.jsonl" for key, stem in names.items()}
    rows = {k: read_rows(f) for k, f in files.items()}
    if rows["plus"] != rows["train"] + rows["added"]:
        raise ValueError("기존 train과 신규 문항의 결합이 일치하지 않습니다.")
    actual = Counter((r["source"], r["type"]) for r in rows["added"])
    if actual != ADDITIONS or len(rows["train"]) != 54726:
        raise ValueError(f"수량 또는 기본 train 불일치: {actual}")
    paths = {k: {r["image"] for r in v} for k, v in rows.items()}
    ids = {k: {r["id"] for r in v} for k, v in rows.items()}
    if len(paths["added"]) != 20000 or len(ids["added"]) != 20000:
        raise ValueError("추가분에서 이미지 또는 문항 ID 중복")
    if any(ids["added"] & ids[k] or paths["added"] & paths[k] for k in ("train", "val", "test")):
        raise ValueError("기존 분할과 추가분의 이미지 경로 또는 문항 ID 중복")
    for source in {r["source"] for r in rows["plus"]}:
        if read_rows(root / "by_source" / source / "train_plus.jsonl") != [r for r in rows["plus"] if r["source"] == source]:
            raise ValueError(f"출처별 JSONL 불일치: {source}")
    bands = Counter()
    for r in rows["added"]:
        if r["split"] != "train" or not r["question"] or not r["answer"]:
            raise ValueError(r["id"])
        if r["type"] == "count":
            if not visual_count(r["question"], r["answer"]):
                raise ValueError(r["id"])
            bands["5-9" if int(r["answer"]) < 10 else "10+"] += 1
        if r["source"] == "gqa" and r["answer"] in {"yes", "no"}:
            raise ValueError(r["id"])
    if bands != {"5-9": 2800, "10+": 1200}:
        raise ValueError(f"계수 분포 불일치: {bands}")
    with ThreadPoolExecutor(max_workers=6) as workers:
        images = dict(workers.map(partial(fingerprint_file, root), sorted(set.union(*paths.values()))))
    results = {}
    for left, right in [("added", "train"), ("added", "val"), ("added", "test"), ("added", "added"),
                        ("train", "val"), ("train", "test")]:
        check = compare(paths[left], paths[right], images, within=left == right,
                        review=left == "added" and right in ("val", "test"))
        results[f"{left}__{right}"] = check
        if left == "added" and (check["similar_pairs"] or check["same_bytes"] or check["same_pixels"] or check.get("wider_candidates")):
            raise ValueError(f"추가분 중복: {left}/{right}: {check}")
    return dict(splits={k:dict(rows=len(v), images=len(paths[k]), sha256=sha256(files[k].read_bytes()).hexdigest())
                        for k,v in rows.items()}, count_bands=bands, comparisons=results,
                added_by_source_type={f"{s}/{t}":n for (s,t),n in actual.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/vqa"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(args.report, flush=True)
