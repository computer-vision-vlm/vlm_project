"""lmms-lab/VQAv2에서 프로젝트 문항을 선별한다."""
from . import hub
from .hub import img_bytes, rules

REPO_ID = "lmms-lab/VQAv2"
TRAIN_TARGETS = {"count": 5031, "attribute": 5712}


def read_train_val(writer, args):
    for i in range(args.vqav2_shards):
        for r in hub.shard(REPO_ID, f"data/validation-{i:05d}-of-00068.parquet"):
            ans = r["multiple_choice_answer"].strip().lower()
            typ = rules.vqav2_type(r["question_type"], ans)
            if typ is None:
                continue
            answers = [x["answer"] for x in rules.literal(r["answers"])]
            writer.add(source="vqav2", typ=typ, split=rules.split_by_hash(f"vqav2{r['image_id']}", args.val_ratio),
                  image_id=str(r["image_id"]), data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def read_test(writer, args, rng):
    for i in range(args.vqav2_shards, args.vqav2_shards + 2):
        for r in hub.shard(REPO_ID, f"data/validation-{i:05d}-of-00068.parquet"):
            ans = r["multiple_choice_answer"].strip().lower()
            typ = rules.vqav2_type(r["question_type"], ans)
            if typ is None:
                continue
            writer.add(source="vqav2", typ=typ, image_id=str(r["image_id"]), data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=[x["answer"] for x in rules.literal(r["answers"])],
                  qid=r["question_id"])


def read_training_pool(writer, args):
    for i in range(args.vqav2_shards + 2, 68):              # +2: test가 쓰는 shard
        if writer.full("vqav2"):
            break
        f = f"data/validation-{i:05d}-of-00068.parquet"
        writer.shards["vqav2"].append(f)
        for r in hub.shard(REPO_ID, f):
            ans = r["multiple_choice_answer"].strip().lower()
            typ = rules.vqav2_type(r["question_type"], ans)
            if typ is None:
                continue
            writer.add(source="vqav2", typ=typ, image_id=str(r["image_id"]), data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=[x["answer"] for x in rules.literal(r["answers"])],
                  qid=r["question_id"])
