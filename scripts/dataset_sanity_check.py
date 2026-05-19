#!/usr/bin/env python3
"""Dataset sanity check for VOC-style segmentation datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sanity-check VOC-style segmentation dataset')
    parser.add_argument('--data-root', type=Path, required=True, help='Path like RICE/VOC2012')
    parser.add_argument('--image-dir', default='JPEGImages', help='Image directory under data-root')
    parser.add_argument('--mask-dir', default='SegmentationClass', help='Mask directory under data-root')
    parser.add_argument('--split-dir', default='ImageSets/Segmentation', help='Split directory under data-root')
    parser.add_argument(
        '--splits',
        nargs='*',
        default=['train.txt', 'val.txt', 'trainval.txt', 'test.txt'],
        help='Split files to validate if present',
    )
    parser.add_argument('--check-size', type=int, default=50, help='Check image/mask size on up to N pairs')
    return parser.parse_args()


def collect_stems(directory: Path, suffixes: Sequence[str]) -> Set[str]:
    stems: Set[str] = set()
    for suffix in suffixes:
        for path in directory.glob(f'*{suffix}'):
            stems.add(path.stem)
    return stems


def read_split_ids(split_file: Path) -> List[str]:
    ids: List[str] = []
    for line in split_file.read_text(encoding='utf-8').splitlines():
        item = line.strip()
        if item:
            ids.append(item)
    return ids


def resolve_image_path(image_dir: Path, stem: str) -> Optional[Path]:
    for suffix in ('.jpg', '.jpeg', '.png'):
        candidate = image_dir / f'{stem}{suffix}'
        if candidate.exists():
            return candidate
    return None


def maybe_read_size(path: Path) -> Optional[Tuple[int, int]]:
    try:
        from PIL import Image
    except Exception:
        return None
    with Image.open(path) as img:
        return img.size


def check_sizes(image_dir: Path, mask_dir: Path, stems: Iterable[str], limit: int) -> Tuple[int, List[str], bool]:
    if limit <= 0:
        return 0, [], True

    checked = 0
    mismatches: List[str] = []
    size_supported = False

    for stem in sorted(stems):
        if checked >= limit:
            break
        image_path = resolve_image_path(image_dir, stem)
        mask_path = mask_dir / f'{stem}.png'
        if not image_path or not mask_path.exists():
            continue

        image_size = maybe_read_size(image_path)
        mask_size = maybe_read_size(mask_path)
        if image_size is None or mask_size is None:
            return checked, mismatches, False

        size_supported = True
        checked += 1
        if image_size != mask_size:
            mismatches.append(f'{stem}: image={image_size}, mask={mask_size}')

    return checked, mismatches, size_supported


def main() -> int:
    args = parse_args()

    data_root: Path = args.data_root
    image_dir = data_root / args.image_dir
    mask_dir = data_root / args.mask_dir
    split_dir = data_root / args.split_dir

    if not data_root.exists():
        print(f'[ERROR] data root does not exist: {data_root}')
        return 1
    if not image_dir.exists() or not mask_dir.exists():
        print(f'[ERROR] expected directories not found: {image_dir} and/or {mask_dir}')
        return 1

    image_stems = collect_stems(image_dir, ('.jpg', '.jpeg', '.png'))
    mask_stems = collect_stems(mask_dir, ('.png',))

    print('[INFO] Dataset summary')
    print(f'  data_root: {data_root}')
    print(f'  images: {len(image_stems)}')
    print(f'  masks:  {len(mask_stems)}')

    images_without_masks = sorted(image_stems - mask_stems)
    masks_without_images = sorted(mask_stems - image_stems)

    print(f'  images_without_masks: {len(images_without_masks)}')
    print(f'  masks_without_images: {len(masks_without_images)}')

    if images_without_masks:
        print('  sample images_without_masks:', images_without_masks[:10])
    if masks_without_images:
        print('  sample masks_without_images:', masks_without_images[:10])

    split_errors: Dict[str, Dict[str, List[str]]] = {}
    split_union: Set[str] = set()

    for split_name in args.splits:
        split_file = split_dir / split_name
        if not split_file.exists():
            continue
        ids = read_split_ids(split_file)
        unique_ids = set(ids)
        split_union.update(unique_ids)

        missing_images = sorted([i for i in unique_ids if i not in image_stems])
        missing_masks = sorted([i for i in unique_ids if i not in mask_stems])
        duplicates = len(ids) - len(unique_ids)

        print(f'[INFO] split={split_name}: entries={len(ids)}, unique={len(unique_ids)}, duplicates={duplicates}')
        print(f'       missing_images={len(missing_images)}, missing_masks={len(missing_masks)}')

        if missing_images or missing_masks:
            split_errors[split_name] = {
                'missing_images': missing_images,
                'missing_masks': missing_masks,
            }

    checked, mismatches, size_supported = check_sizes(image_dir, mask_dir, split_union or image_stems, args.check_size)
    if size_supported:
        print(f'[INFO] size check: checked={checked}, mismatches={len(mismatches)}')
        if mismatches:
            print('  sample size mismatches:', mismatches[:10])
    else:
        print('[WARN] size check skipped: Pillow is not available')

    has_error = bool(images_without_masks or masks_without_images or split_errors or mismatches)
    if has_error:
        print('[FAIL] Dataset sanity check found issues')
        return 1

    print('[OK] Dataset sanity check passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
