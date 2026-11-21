"""kevinnejad/clevr_val에서 프로젝트 문항을 선별한다."""
from pathlib import Path

from . import hub
from .hub import img_bytes, rules

REPO_ID = "kevinnejad/clevr_val"
TRAIN_TARGETS = {"count": 5000, "attribute": 3202, "spatial": 4781}


def read_train_val(writer, args):
    for i in range(args.clevr_shards):
        for k, r in enumerate(hub.shard(REPO_ID, f"shard_{i:05d}.parquet")):
            typ = rules.clevr_type(r["question_type"], r["question"])
            if typ is None:
                continue
            image_id = Path(r["filename"]).stem
            writer.add(source="clevr", typ=typ, split=rules.split_by_hash("clevr" + image_id, args.val_ratio),
                  image_id=image_id, data=img_bytes(r["image"]), question=r["question"], answer=r["answer"],
                  qid=f"{i}_{k}")


def read_test(writer, args, rng):
    i = args.clevr_shards
    for k, r in enumerate(hub.shard(REPO_ID, f"shard_{i:05d}.parquet")):
        typ = rules.clevr_type(r["question_type"], r["question"])
        if typ is None:
            continue
        writer.add(source="clevr", typ=typ, image_id=Path(r["filename"]).stem, data=img_bytes(r["image"]),
              question=r["question"], answer=r["answer"], qid=f"{i}_{k}")


def read_training_pool(writer, args):
    for i in range(args.clevr_shards + 1, 15):              # +1: test가 쓰는 shard
        if writer.full("clevr"):
            break
        f = f"shard_{i:05d}.parquet"
        writer.shards["clevr"].append(f)
        rows = list(enumerate(hub.shard(REPO_ID, f)))
        writer.rng.shuffle(rows)                              # 한 이미지의 문항이 연달아 있어 순서를 섞는다
        for k, r in rows:
            typ = rules.clevr_type(r["question_type"], r["question"])
            if typ is None:
                continue
            writer.add(source="clevr", typ=typ, image_id=Path(r["filename"]).stem, data=img_bytes(r["image"]),
                  question=r["question"], answer=r["answer"], qid=f"{i}_{k}")
