from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

# scripts/ 아래에 있는 이 파일을 기준으로 프로젝트 루트 경로를 얻는다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# CLEVR 원본 질문 JSON과 이미지를 읽어 지정 개수의 VQA JSONL을 생성한다.
# 실제 학습용 대규모 데이터 구축이 아닌 파이프라인 점검용 소규모 샘플 생성기다.
def convert(split: str, source: Path, destination: Path, count: int) -> int:
    questions_path = source / 'questions' / f'CLEVR_{split}_questions.json'
    if not questions_path.is_file():
        raise FileNotFoundError(f'Question file missing: {questions_path}')
    # CLEVR 질문 파일은 questions 리스트 안에 이미지 파일명/질문/정답을 담고 있다.
    questions = json.loads(questions_path.read_text(encoding='utf-8'))['questions']

    # 하나의 이미지에서 질문 하나만 선택해 작은 샘플에서도 다양한 이미지를 사용한다.
    selected = []
    seen = set()
    for q in questions:
        filename = q['image_filename']
        if filename not in seen:
            selected.append(q)
            seen.add(filename)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f'{split}: requested {count} different images, found {len(selected)}')

    # JSONL을 쓰기 전에 해당 이미지가 모두 존재하는지 검사한다.
    for q in selected:
        img = source / 'images' / split / q['image_filename']
        if not img.is_file():
            raise FileNotFoundError(f'Image missing: {img}')

    # 기존 VQADataset이 읽을 수 있도록 이미지를 출력 폴더 아래로 복사한다.
    image_dir = destination / 'images' / 'clevr'
    image_dir.mkdir(parents=True, exist_ok=True)
    output_lines = []
    for q in selected:
        filename = q['image_filename']
        shutil.copy2(source / 'images' / split / filename, image_dir / filename)
        # 한 줄에 하나의 샘플: 이미지 상대 경로, 질문, 정답, 메타데이터.
        output_lines.append(json.dumps({
            'id': f'clevr_{split}_{q["question_index"]}',
            'image': f'images/clevr/{filename}',
            'question': q['question'],
            'answer': str(q['answer']),
            'type': 'clevr',
            'source': 'clevr',
            'split': split,
        }, ensure_ascii=False))
    # train.jsonl 또는 val.jsonl을 UTF-8 JSON Lines 형식으로 저장한다.
    (destination / f'{split}.jsonl').write_text('\n'.join(output_lines) + '\n', encoding='utf-8')
    return len(selected)


# 명령행 옵션으로 원본 CLEVR 경로와 train/val 샘플 수를 받는다.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Original CLEVR data folder')
    parser.add_argument('--destination', type=Path, default=PROJECT_ROOT / 'data' / 'vqa')
    parser.add_argument('--train-count', type=int, default=8)
    parser.add_argument('--val-count', type=int, default=4)
    args = parser.parse_args()
    if args.train_count < 1 or args.val_count < 1:
        parser.error('counts must be positive')
    source = args.source.resolve()
    dest = args.destination.resolve()
    # train/val을 각각 별도 질문 파일과 이미지 디렉터리에서 생성한다.
    for split, count in (('train', args.train_count), ('val', args.val_count)):
        n = convert(split, source, dest, count)
        print(f'{split}: {n} entries -> {dest / (split + ".jsonl")}')
    print('Smoke-test dataset ready:', dest)


if __name__ == '__main__':
    main()
