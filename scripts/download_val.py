"""VQA val 분할의 이미지와 val.jsonl을 생성한다."""
if __package__:
    from .download_data import main
else:
    from download_data import main


if __name__ == "__main__":
    main("val")
