"""JPEG 저장과 분할 간 유사 이미지 검사를 담당한다."""
import collections
import io
from pathlib import Path

import numpy as np
from PIL import Image


def img_bytes(v) -> bytes:
    return v["bytes"] if isinstance(v, dict) else v


def is_jpeg(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff"


def write_jpeg(path: Path, data: bytes, rgb: Image.Image | None = None) -> None:
    """JPEG는 원본 바이트를 보존하고 다른 형식은 RGB JPEG로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_jpeg(data):
        path.write_bytes(data)
    elif rgb is not None:
        rgb.save(path, quality=92)
    else:
        with Image.open(io.BytesIO(data)) as image:
            image.convert("RGB").save(path, quality=92)


def dhash(image: Image.Image) -> int:
    """9x8 흑백 축소 후 가로 인접 픽셀 대소 비교 → 64bit. 재인코딩·리사이즈에 강하다."""
    g = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class NearDuplicateIndex:
    """이미지 해시 모음. 해밍 거리 max_distance 이하면 같은 사진으로 본다."""

    def __init__(self, hashes: list[int], max_distance: int):
        self.hashes = np.array(hashes, dtype=np.uint64)
        self.max_distance = max_distance

    def is_duplicate(self, h: int) -> bool:
        x = np.bitwise_xor(self.hashes, np.uint64(h))
        distances = _POPCOUNT[x.view(np.uint8)].reshape(-1, 8).sum(axis=1)
        return bool((distances <= self.max_distance).any())

    def add(self, h: int):
        self.hashes = np.append(self.hashes, np.uint64(h))


class ImageHasher:
    """저장된 이미지의 dHash를 계산하고, 같은 실행 안에서는 다시 계산하지 않는다."""

    def __init__(self, root: Path):
        self.root = root
        self.cache: dict[str, int] = {}

    def __call__(self, rel: str) -> int:
        if rel not in self.cache:
            with Image.open(self.root / rel) as im:
                self.cache[rel] = dhash(im)
        return self.cache[rel]


def image_ids_by_source(splits):
    """같은 출처에서 이미 사용한 이미지 ID를 수집한다."""
    used_ids = collections.defaultdict(set)
    for rows in splits.values():
        for row in rows:
            used_ids[row["source"]].add(Path(row["image"]).stem)
    return used_ids


def image_index(rows, hasher: ImageHasher, max_distance: int):
    """지정된 분할의 사진당 한 번씩 dHash를 등록한다. 출처가 달라도 서로 비교한다."""
    paths = sorted({row["image"] for row in rows})
    return NearDuplicateIndex([hasher(path) for path in paths], max_distance)
