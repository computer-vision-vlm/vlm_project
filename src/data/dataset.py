from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import json


class VQADataset(Dataset):
    def __init__(self, jsonl_path, preprocessor):
        self.jsonl_path = Path(jsonl_path)
        self.image_root = self.jsonl_path.parent
        self.preprocessor = preprocessor

        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        image_path = self.image_root / row["image"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        return self.preprocessor(
            image=image,
            question=row["question"],
            answer= row.get("answer", None)
        )

