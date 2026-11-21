"""vikhyatk/tallyqa-test에서 프로젝트 문항을 선별한다."""
from . import hub
from .hub import img_bytes, rules

REPO_ID = "vikhyatk/tallyqa-test"
TRAIN_TARGETS = {"count": 6000}


def read_train_val(writer, args):
    """TallyQA: 실사진 counting. 이미지당 최대 2문항."""
    for i in range(args.tallyqa_shards):
        for k, r in enumerate(hub.shard(REPO_ID, f"data/test-{i:05d}-of-00019.parquet")):
            image_id = f"{i:02d}_{k:05d}"
            split = rules.split_by_hash("tallyqa" + image_id, args.val_ratio)
            qas = rules.literal(r["qa"])
            writer.rng.shuffle(qas)
            for j, qa in enumerate(qas[:2]):
                writer.add(source="tallyqa", typ="count", split=split, image_id=image_id, data=img_bytes(r["image"]),
                      question=qa["question"], answer=str(qa["answer"]), qid=f"{image_id}_{j}")


def read_test(writer, args, rng):
    i = args.tallyqa_shards
    for k, r in enumerate(hub.shard(REPO_ID, f"data/test-{i:05d}-of-00019.parquet")):
        qa = rng.choice(rules.literal(r["qa"]))
        writer.add(source="tallyqa", typ="count", image_id=f"{i:02d}_{k:05d}", data=img_bytes(r["image"]),
              question=qa["question"], answer=str(qa["answer"]), qid=f"{i:02d}_{k:05d}")


def read_training_pool(writer, args):
    for i in range(args.tallyqa_shards + 1, 19):            # +1: test가 쓰는 shard
        if writer.full("tallyqa"):
            break
        f = f"data/test-{i:05d}-of-00019.parquet"
        writer.shards["tallyqa"].append(f)
        for k, r in enumerate(hub.shard(REPO_ID, f)):
            image_id = f"{i:02d}_{k:05d}"
            qas = rules.literal(r["qa"])
            writer.rng.shuffle(qas)
            for j, qa in enumerate(qas):
                writer.add(source="tallyqa", typ="count", image_id=image_id, data=img_bytes(r["image"]),
                      question=qa["question"], answer=str(qa["answer"]), qid=f"{image_id}_{j}")
