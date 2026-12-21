import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from split_dataset import (
    DATASETS,
    IMAGE_EXTENSIONS,
    SPLIT_RATIOS,
    get_leaf_id,
)


def check_leaf_leakage(data_dir, dataset, leaf_map):
    categories = DATASETS[dataset]

    leaf_splits = defaultdict(set)
    leaf_images = defaultdict(list)

    total_images = 0
    total_mapped = 0
    total_unmapped = 0

    for split in SPLIT_RATIOS:
        split_dir = data_dir / split

        if not split_dir.is_dir():
            raise FileNotFoundError(split_dir)

        mapped = 0
        unmapped = 0

        images = sorted(
            path for path in split_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not images:
            raise ValueError(f"No images found: {split_dir}")

        for image in images:
            label = image.relative_to(split_dir).parts[0]

            candidates = {
                leaf_id
                for category, category_label in categories.items()
                if category_label == label
                if (leaf_id := get_leaf_id(
                    image, category, leaf_map
                )) is not None
            }

            if len(candidates) != 1:
                unmapped += 1
                continue

            leaf_id = next(iter(candidates))

            leaf_splits[leaf_id].add(split)
            leaf_images[leaf_id].append(image)

            mapped += 1

        total_images += len(images)
        total_mapped += mapped
        total_unmapped += unmapped

        print(f"\n{split}")
        print(f"  Total images: {len(images)}")
        print(f"  Mapped images: {mapped}")
        print(f"  Unmapped images: {unmapped}")

    leaking_leaves = {
        leaf_id: splits
        for leaf_id, splits in leaf_splits.items()
        if len(splits) > 1
    }

    print("\n=== Summary ===")
    print(f"Total images: {total_images}")
    print(f"Mapped images: {total_mapped}")
    print(f"Unmapped images: {total_unmapped}")
    print(f"Unique leaf IDs: {len(leaf_splits)}")
    print(f"Leaking leaf IDs: {len(leaking_leaves)}")

    print("\n=== Split overlap ===")

    for first, second in combinations(SPLIT_RATIOS, 2):
        overlap = sum(
            first in splits and second in splits
            for splits in leaf_splits.values()
        )

        print(f"{first} / {second}: {overlap}")

    if leaking_leaves:
        print("\n=== Leaking leaves ===")

        for leaf_id, splits in sorted(leaking_leaves.items()):
            print(f"\n{leaf_id}: {', '.join(sorted(splits))}")

            for image in leaf_images[leaf_id]:
                print(f"  {image.relative_to(data_dir)}")

        print("\nLeaf-level data leakage detected.")

    elif total_unmapped:
        print(
            "\nNo leakage detected among mapped images."
            "\nUnmapped images remain unverified."
        )

    else:
        print("\nNo leaf-level data leakage detected.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", choices=DATASETS, required=True
    )
    parser.add_argument(
        "--data-dir", type=Path, required=True
    )
    parser.add_argument(
        "--leaf-map", type=Path, required=True
    )

    args = parser.parse_args()

    leaf_map = json.loads(
        args.leaf_map.read_text(encoding="utf-8")
    )

    check_leaf_leakage(
        args.data_dir,
        args.dataset,
        leaf_map,
    )


if __name__ == "__main__":
    main()