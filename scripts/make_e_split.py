"""실험 E용 이어 학습 데이터(train_e.jsonl)를 train_plus.jsonl에서 뽑는다.

E는 D+ 가중치에서 이어 학습하므로 새 이미지를 받지 않고, 이미 만든 train_plus 문항 일부를 다시 쓴다.
D+에서 정답이 5 이상인 실사진 수량 문항을 몰아 넣어 작은 수를 크게 답하는 쏠림이 생겼으므로,
그 문항만 개수를 제한하고 나머지는 출처×유형 비율대로 뽑는다. seed가 같으면 결과도 같다.
"""
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

NATURAL_COUNT_SOURCES = ("vqav2", "tallyqa")


def is_large_natural_count(row: dict, threshold: int) -> bool:
    return (row["type"] == "count" and row["source"] in NATURAL_COUNT_SOURCES
            and row["answer"].isdigit() and int(row["answer"]) >= threshold)


def proportional_quotas(groups: dict, total: int) -> dict:
    """그룹 크기에 비례해 total을 나눈다. 반올림 오차는 나머지가 큰 그룹부터 1씩 더한다."""
    size = sum(len(rows) for rows in groups.values())
    exact = {key: total * len(rows) / size for key, rows in groups.items()}
    quotas = {key: int(value) for key, value in exact.items()}
    for key in sorted(exact, key=lambda k: (-(exact[k] - quotas[k]), k))[:total - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def build(rows: list[dict], total: int, large_count: int, threshold: int, seed: int):
    rng = random.Random(seed)
    large = [r for r in rows if is_large_natural_count(r, threshold)]
    others = [r for r in rows if not is_large_natural_count(r, threshold)]
    keep_large = rng.sample(large, min(large_count, len(large)))
    groups = collections.defaultdict(list)
    for r in others:
        groups[(r["source"], r["type"])].append(r)
    quotas = proportional_quotas(dict(sorted(groups.items())), total - len(keep_large))
    picked = list(keep_large)
    for key in sorted(groups):
        picked.extend(rng.sample(groups[key], quotas[key]))
    rng.shuffle(picked)
    return picked, len(large)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=Path("data/vqa/train_plus.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/vqa/train_e.jsonl"))
    ap.add_argument("--total", type=int, default=30000, help="뽑을 전체 문항 수")
    ap.add_argument("--large-count", type=int, default=600,
                    help="정답이 threshold 이상인 실사진(VQAv2·TallyQA) 수량 문항의 최대 개수")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.src, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.total > len(rows):
        raise ValueError(f"--total({args.total})이 원본 문항 수({len(rows)})보다 큽니다.")
    picked, large_available = build(rows, args.total, args.large_count, args.threshold, args.seed)

    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked), encoding="utf-8")
    stats = {
        "source_file": str(args.src),
        "source_sha256": hashlib.sha256(args.src.read_bytes()).hexdigest(),
        "source_rows": len(rows),
        "total": len(picked),
        "images": len({r["image"] for r in picked}),
        "large_natural_count": {"threshold": args.threshold, "available": large_available,
                                "kept": sum(is_large_natural_count(r, args.threshold) for r in picked)},
        "by_type": dict(sorted(collections.Counter(r["type"] for r in picked).items())),
        "by_source_type": {f"{s}/{t}": n for (s, t), n in
                           sorted(collections.Counter((r["source"], r["type"]) for r in picked).items())},
        "seed": args.seed,
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    stats_path = args.out.with_name(args.out.stem + "_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
