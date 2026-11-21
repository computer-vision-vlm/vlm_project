"""lmms-lab/textvqa에서 프로젝트 문항을 선별한다."""
from . import hub
from .hub import img_bytes, rules

REPO_ID = "lmms-lab/textvqa"
TRAIN_TARGETS = {"ocr": 10000}
DPLUS_TARGETS = {"ocr": 16000}


def read_train_val(writer, args):
    files = [("train", f"data/train-{i:05d}-of-00020.parquet") for i in range(args.textvqa_train_shards)] + \
            [("val", f"data/validation-{i:05d}-of-00003.parquet") for i in range(args.textvqa_val_shards)]
    for split, f in files:
        if split not in writer.rows:
            continue
        for r in hub.shard(REPO_ID, f):
            picked = rules.textvqa_answer(r)
            if picked is None:
                continue
            ans, answers = picked
            writer.add(source="textvqa", typ="ocr", split=split, image_id=r["image_id"], data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def read_test(writer, args, rng):
    i = args.textvqa_val_shards
    for r in hub.shard(REPO_ID, f"data/validation-{i:05d}-of-00003.parquet"):
        picked = rules.textvqa_answer(r)
        if picked is None:
            continue
        ans, answers = picked
        writer.add(source="textvqa", typ="ocr", image_id=r["image_id"], data=img_bytes(r["image"]),
              question=r["question"], answer=ans, answers=answers, qid=r["question_id"])


def read_training_pool(writer, args):
    for i in range(args.textvqa_train_shards, 20):
        if writer.full("textvqa"):
            break
        f = f"data/train-{i:05d}-of-00020.parquet"
        writer.shards["textvqa"].append(f)
        for r in hub.shard(REPO_ID, f):
            picked = rules.textvqa_answer(r)
            if picked is None:
                continue
            ans, answers = picked
            writer.add(source="textvqa", typ="ocr", image_id=r["image_id"], data=img_bytes(r["image"]),
                  question=r["question"], answer=ans, answers=answers, qid=r["question_id"])
