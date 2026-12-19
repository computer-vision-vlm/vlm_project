from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import json


class VQADataset(Dataset):
    """
    JSONL 한 줄(문항 하나)을 읽어 전처리된 모델 입력으로 돌려준다.
    DataLoader 워커에서 실행될 수 있으므로 모델 객체는 들지 않고 전처리기만 가진다.
    """
    def __init__(self, jsonl_path, preprocessor):
        self.jsonl_path = Path(jsonl_path)
        # JSONL의 image 필드는 JSONL 파일이 있는 폴더(data/vqa/) 기준 상대 경로다.
        self.image_root = self.jsonl_path.parent
        self.preprocessor = preprocessor

        # 원본 row를 순서대로 보관한다. 평가 시 예측과 같은 순서로 정답을 비교하는 데 쓴다.
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        image_path = self.image_root / row["image"]
        # 흑백·RGBA 이미지도 3채널 RGB로 통일한다.
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        return self.preprocessor(
            image=image,
            question=row["question"],
            answer= row.get("answer", None)
        )

