"""공식 TallyQA/VQAv2 train 주석과 COCO train2014 사진으로 5개 이상 계수 문항을 구성한다."""
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

VQA_URL = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/"
TALLY_URL = "https://raw.githubusercontent.com/manoja328/TallyQA_dataset/master/tallyqa.zip"
IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/train2014/"


# 공개 아카이브가 바뀌면 같은 seed만으로 같은 문항을 복원할 수 없다.
ARCHIVE_SHA256 = {
    "v2_Questions_Train_mscoco.zip": "05a64b6e2582d06d7585f5429674a9a33851878be1bff9f8668cdcf792df611e",
    "v2_Annotations_Train_mscoco.zip": "fb101bcefe91422c543c2bb6d70af11eb3119d0ff745ae283d09acdf66250853",
    "tallyqa.zip": "e805199fa25c91d2f9df964920c6c36ce8d6cb941c970176f38a92f971bab5ea",
}


# 단위·가격·연령 등의 숫자 질문을 배제하기 위해 실제로 셀 수 있는 대상 명사만 허용한다.
COUNT_OBJECTS = frozenset("""
people men women girls boys kids children babies adults players skiers surfers riders passengers pedestrians
dogs cats sheep cows horses giraffes zebras elephants animals birds ducks geese bears kittens puppies
cars vehicles bikes bicycles motorcycles trains planes airplanes boats buses trucks skis skateboards surfboards
chairs benches tables desks plates cups glasses bowls bottles forks knives spoons vases pots pans lids
windows panes doors bricks tiles pillars flags signs clocks shelves pictures trees plants flowers roses leaves
donuts doughnuts cupcakes muffins cakes candles carrots oranges apples bananas eggs sandwiches hotdogs
slices pizzas cookies buns sausages strawberries pears lemons fruits vegetables pumpkins peppers tomatoes
lights lamps buttons balls bats boards kites rackets umbrellas suitcases bags backpacks ties hats shoes
wheels tires legs fingers handles drawers pillows books keys boxes jars toothbrushes scissors remotes phones
laptops keyboards monitors refrigerators toilets ropes cones slats stripes steps stairs lockers
toys balloons posts poles seats buckets trophies containers statues tents buildings
""".split())
MODIFIERS = frozenset("red blue green yellow purple white black brown orange small large big little wooden metal parked visible different plastic tennis baseball wine potted cell teddy".split())
NONVISUAL = re.compile(r"\b(could|would|should|capacity|maximum|typically|usually|normally|supposed|hold up to|can fit|can sit|can ride|can this|can the|can it)\b", re.I)


def visual_count(question, answer):
    words = re.findall(r"[a-z]+", question.lower())
    if words[:2] != ["how", "many"] or not 5 <= int(answer) <= 30 or NONVISUAL.search(question):
        return False
    for word in words[2:]:
        if word in COUNT_OBJECTS:
            return True
        if word not in MODIFIERS:
            break
    return False


def download(cache, url):
    path = cache / url.rsplit("/", 1)[-1]
    if path.exists():
        return path
    cache.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                data = response.read()
            with NamedTemporaryFile(dir=cache, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(path)
            return path
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def annotation(cache, url, member, stats):
    path = download(cache, url)
    stats[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if stats[path.name] != ARCHIVE_SHA256[path.name]:
        raise ValueError(f"공식 주석 SHA-256 불일치: {path}")
    with ZipFile(path) as archive, archive.open(member) as file:
        return json.load(file)


def questions(source, cache, stats):
    if source == "tallyqa":
        rows = annotation(cache, TALLY_URL, "train.json", stats)
        for row in rows:
            if row["image"].startswith("train2014/") and row["answer"] >= 5:
                image_id = int(Path(row["image"]).stem.split("_")[-1])
                yield image_id, row["question_id"], row["question"], str(row["answer"]), None
    else:
        question_rows = annotation(cache, VQA_URL + "v2_Questions_Train_mscoco.zip",
                                   "v2_OpenEnded_mscoco_train2014_questions.json", stats)
        texts = {r["question_id"]: r["question"] for r in question_rows["questions"]}
        del question_rows
        rows = annotation(cache, VQA_URL + "v2_Annotations_Train_mscoco.zip",
                          "v2_mscoco_train2014_annotations.json", stats)
        for row in rows["annotations"]:
            answer = row["multiple_choice_answer"]
            if not row["question_type"].startswith("how many") or not answer.isdigit() or int(answer) < 5:
                continue
            answers = [a["answer"] for a in row["answers"]]
            if answers.count(answer) >= 5:
                qid = row["question_id"]
                yield row["image_id"], qid, texts[qid], answer, answers


def collect_counts(writer, source, cache, goals, stats):
    pools = defaultdict(list)
    for row in questions(source, cache, stats):
        if visual_count(row[2], row[3]):
            pools["5-9" if int(row[3]) < 10 else "10+"].append(row)
    rng = random.Random(0)
    for pool in pools.values():
        rng.shuffle(pool)

    def photo(row):
        image_id = row[0]
        path = download(cache / "coco", IMAGE_URL + f"COCO_train2014_{image_id:012d}.jpg")
        return path.read_bytes()

    with ThreadPoolExecutor(max_workers=16) as workers:
        for band, goal in goals.items():
            accepted = 0
            pool = pools[band]
            for start in range(0, len(pool), 64):
                if accepted == goal:
                    break
                group = [r for r in pool[start:start + 64] if r[0] not in writer.coco_ids]
                for row, data in zip(group, workers.map(photo, group)):
                    image_id, qid, question, answer, answers = row
                    if image_id in writer.coco_ids:
                        continue
                    image_key = str(image_id) if source == "vqav2" else f"coco_train_{image_id}"
                    if writer.add(source, "count", image_key, qid, question, answer, answers, data):
                        writer.coco_ids.add(image_id)
                        accepted += 1
                        if accepted == goal:
                            break
            if accepted != goal:
                raise ValueError(f"{source} {band}: {accepted}/{goal}")
