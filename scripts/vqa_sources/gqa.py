"""lmms-lab/GQA에서 프로젝트 문항을 선별한다."""
import collections

from . import hub
from .hub import img_bytes, rules

REPO_ID = "lmms-lab/GQA"
TRAIN_TARGETS = {"attribute": 7000, "spatial": 8000}
DPLUS_TARGETS = {"spatial": 16000}


def gqa_questions_by_image(q_file: str) -> dict[str, list]:
    by_image: dict[str, list] = collections.defaultdict(list)
    for r in hub.shard(REPO_ID, q_file):
        typ = rules.gqa_type(r)
        if typ is not None:
            by_image[r["imageId"]].append((typ, r))
    return by_image


def read_train_val(writer, args):
    """프로젝트 분할은 val_balanced → train, testdev → val. 이미지당 유형별 최대 2문항."""
    plan = {
        "train": ("val_balanced_instructions/val-00000-of-00001.parquet",
                  [f"val_balanced_images/val-{i:05d}-of-00003.parquet" for i in range(args.gqa_image_shards)]),
        "val": ("testdev_balanced_instructions/testdev-00000-of-00001.parquet",
                ["testdev_balanced_images/testdev-00000-of-00001.parquet"]),
    }
    for split in writer.rows:
        q_file, img_files = plan[split]
        by_image = gqa_questions_by_image(q_file)
        for f in img_files:
            for img in hub.shard(REPO_ID, f):
                qs = by_image.get(img["id"])
                if not qs:
                    continue
                writer.rng.shuffle(qs)
                per_type = collections.Counter()
                for typ, r in qs:
                    if per_type[typ] >= 2:          # 이미지당 유형별 최대 2문항 → 다양성
                        continue
                    if writer.add(source="gqa", typ=typ, split=split, image_id=img["id"], data=img_bytes(img["image"]),
                             question=r["question"], answer=r["answer"], qid=r["id"]):
                        per_type[typ] += 1


def read_test(writer, args, rng):
    by_image = gqa_questions_by_image("val_balanced_instructions/val-00000-of-00001.parquet")
    for i in range(args.gqa_image_shards):
        for img in hub.shard(REPO_ID, f"val_balanced_images/val-{i:05d}-of-00003.parquet"):
            qs = by_image.get(img["id"])
            if not qs:
                continue
            typ, r = rng.choice(qs)
            writer.add(source="gqa", typ=typ, image_id=img["id"], data=img_bytes(img["image"]),
                  question=r["question"], answer=r["answer"], qid=r["id"])


def read_training_pool(writer, args):
    """GQA train_balanced (기본 문항과 평가 분할은 val_balanced·testdev만 사용)."""
    by_image = gqa_questions_by_image("train_balanced_instructions/train-00000-of-00001.parquet")
    for i in range(21):
        if writer.full("gqa"):
            break
        f = f"train_balanced_images/train-{i:05d}-of-00021.parquet"
        writer.shards["gqa"].append(f)
        for img in hub.shard(REPO_ID, f):
            qs = by_image.get(img["id"])
            if not qs:
                continue
            writer.rng.shuffle(qs)
            for typ, r in qs:
                writer.add(source="gqa", typ=typ, image_id=img["id"], data=img_bytes(img["image"]),
                      question=r["question"], answer=r["answer"], qid=r["id"],
                      kind=rules.spatial_answer_kind(r["answer"]) if typ == "spatial" else None)
