"""공유 parquet 리더와 VQA 문항 선별 규칙."""
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

if "." in __package__:
    from .. import vqa_rules as rules
    from ..vqa_images import img_bytes
else:
    import vqa_rules as rules
    from vqa_images import img_bytes


def shard(repo: str, filename: str):
    """HF Hub에서 parquet 파일 하나를 받아(캐시 사용) 행을 dict로 하나씩 돌려준다."""
    path = hf_hub_download(repo, filename, repo_type="dataset")
    pf = pq.ParquetFile(path)
    print(f"  [{repo}] {filename} rows={pf.metadata.num_rows}", flush=True)
    for rg in range(pf.num_row_groups):
        yield from pf.read_row_group(rg).to_pylist()
