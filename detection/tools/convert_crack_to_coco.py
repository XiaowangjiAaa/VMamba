"""Convert YOLO polygon instances to COCO without merging separate instances."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image


def convert_split(root, split, output_dir):
    image_dir = root / 'images' / split
    label_dir = root / 'labels' / split
    paths = sorted(p for p in image_dir.iterdir()
                   if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
    if not paths:
        raise ValueError(f'No images in {image_dir}')
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError(f'Duplicate image stems in {image_dir}')
    image_stems = {p.stem for p in paths}
    orphan_labels = [p.name for p in label_dir.glob('*.txt') if p.stem not in image_stems]
    if orphan_labels:
        raise ValueError(f'Orphan labels in {label_dir}: {orphan_labels[:5]}')
    images, annotations = [], []
    empty = 0
    for image_id, path in enumerate(paths, 1):
        with Image.open(path) as image:
            width, height = image.size
        images.append(dict(id=image_id, file_name=path.name, width=width, height=height))
        label = label_dir / (path.stem + '.txt')
        if not label.is_file():
            raise FileNotFoundError(f'Missing label: {label}; use an empty file for negatives')
        lines = [line for line in label.read_text(encoding='utf-8').splitlines() if line.strip()]
        empty += not lines
        for line_no, line in enumerate(lines, 1):
            values = list(map(float, line.split()))
            context = f'{label}:{line_no}'
            if (len(values) < 7 or (len(values) - 1) % 2 or values[0] != 0
                    or not all(math.isfinite(v) and 0 <= v <= 1 for v in values[1:])):
                raise ValueError(f'Invalid single-class YOLO polygon at {context}')
            points = [(values[i] * width, values[i + 1] * height)
                      for i in range(1, len(values), 2)]
            xs, ys = zip(*points)
            area = abs(sum(x * points[(i + 1) % len(points)][1]
                           - points[(i + 1) % len(points)][0] * y
                           for i, (x, y) in enumerate(points))) / 2
            if len(set(points)) < 3 or area <= 0:
                raise ValueError(f'Degenerate polygon at {context}')
            annotations.append(dict(
                id=len(annotations) + 1, image_id=image_id, category_id=1,
                segmentation=[[v for point in points for v in point]],
                bbox=[min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                area=area, iscrowd=0))
    result = dict(images=images, annotations=annotations,
                  categories=[dict(id=1, name='crack')],
                  info=dict(description='Local crack-seg YOLO polygon conversion'))
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f'instances_{split}.json'
    destination.write_text(json.dumps(result, separators=(',', ':')), encoding='utf-8')
    print(f'{split}: {len(images)} images, {len(annotations)} instances, '
          f'{empty} negatives -> {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'crack-seg')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    for split in ('train', 'val', 'test'):
        convert_split(args.data_root, split, args.output_dir or args.data_root / 'annotations')


if __name__ == '__main__':
    main()
