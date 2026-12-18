import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from check_duplicates import calculate_sha256


SEED = 42

SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

DATASETS = {
    "tomato": {
        "Tomato___healthy": "healthy",
        "Tomato___Bacterial_spot": "diseased",
        "Tomato___Early_blight": "diseased",
        "Tomato___Late_blight": "diseased",
        "Tomato___Tomato_mosaic_virus": "diseased",
    },
    "strawberry": {
        "Strawberry___healthy": "healthy",
        "Strawberry___Leaf_scorch": "diseased",
    },
}


def get_leaf_id(
    image: Path,
    category: str,
    leaf_map: dict,
) -> str | None:
    """Look up the physical leaf ID."""

    key = image.stem.split("___")[-1]
    key = key.lower().replace("_final_masked", "")
    key = key.split("copy", 1)[0].strip()

    candidates = leaf_map.get(key, [])

    matches = {
        candidate
        for candidate in candidates
        if candidate.startswith(f"{category}:::")
    }

    if len(matches) == 1:
        return next(iter(matches))

    return None


def collect_images(
    source_dir, categories, leaf_map, mapped_only=False
):
    """Collect unique images with verified leaf IDs."""

    hash_groups = defaultdict(list)

    # Collect all images, including images without leaf IDs.
    for category, label in categories.items():
        category_dir = source_dir / category

        if not category_dir.is_dir():
            raise FileNotFoundError(category_dir)

        images = sorted(
            path for path in category_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not images:
            raise ValueError(f"No images found: {category_dir}")

        for image in images:
            file_hash = calculate_sha256(image)
            leaf_id = get_leaf_id(image, category, leaf_map)

            hash_groups[file_hash].append({
                "image": image,
                "category": category,
                "label": label,
                "leaf_id": leaf_id,
                "sha256": file_hash,
            })

    total_images = sum(
        len(group) for group in hash_groups.values()
    )

    duplicate_count = total_images - len(hash_groups)

    records = []
    unmapped_count = 0

    # Process each group of identical images.
    for group in hash_groups.values():
        category_names = {
            record["category"] for record in group
        }

        if len(category_names) > 1:
            raise ValueError(
                "Duplicate images with conflicting categories."
            )

        mapped_records = [
            record for record in group
            if record["leaf_id"] is not None
        ]

        if not mapped_records:
            unmapped_count += 1
            continue

        leaf_ids = {
            record["leaf_id"] for record in mapped_records
        }

        if len(leaf_ids) > 1:
            raise ValueError(
                "Duplicate images with conflicting leaf IDs."
            )

        # Keep one image with a verified leaf ID.
        records.append(mapped_records[0])

    print(f"Total images: {total_images}")
    print(f"Duplicate images excluded: {duplicate_count}")
    print(f"Unique images: {len(hash_groups)}")
    print(f"Unmapped unique images: {unmapped_count}")
    print(f"Selected images: {len(records)}")

    if unmapped_count and not mapped_only:
        raise ValueError(
            "Unmapped images found. Use --mapped-only "
            "to exclude them."
        )

    if not records:
        raise ValueError("No images selected.")

    print("\nSelected images by category:")

    for category in categories:
        count = sum(
            record["category"] == category
            for record in records
        )
        print(f"  {category}: {count}")

    return records


def split_groups(records):
    """Split images while keeping each leaf in one split."""

    rng = random.Random(SEED)

    category_groups = defaultdict(
        lambda: defaultdict(list)
    )

    for record in records:
        category = record["category"]
        leaf_id = record["leaf_id"]

        category_groups[category][leaf_id].append(record)

    results = []

    for category, groups in category_groups.items():
        groups = list(groups.values())
        rng.shuffle(groups)

        total = sum(len(group) for group in groups)

        targets = {
            split: total * ratio
            for split, ratio in SPLIT_RATIOS.items()
        }

        counts = {
            split: 0 for split in SPLIT_RATIOS
        }

        for group in groups:
            split = max(
                SPLIT_RATIOS,
                key=lambda s: targets[s] - counts[s],
            )

            for record in group:
                record["split"] = split
                results.append(record)

            counts[split] += len(group)

        if any(count == 0 for count in counts.values()):
            raise ValueError(
                f"Empty split for category: {category}"
            )

        print(f"\n{category}")

        for split, count in counts.items():
            print(f"  {split:5} | {count:4} images")

    return results


def save_dataset(records, source_dir, output_dir):
    """Copy split images and save a manifest."""

    output_dir.mkdir(parents=True, exist_ok=False)

    for record in records:
        destination = (
            output_dir
            / record["split"]
            / record["label"]
        )

        destination.mkdir(parents=True, exist_ok=True)

        image = record["image"]

        filename = f"{record['category']}__{image.name}"
        output_path = destination / filename

        shutil.copy2(image, output_path)

        record["destination"] = output_path.relative_to(
            output_dir
        ).as_posix()

    manifest_path = output_dir / "manifest.csv"

    with manifest_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "source",
            "category",
            "label",
            "leaf_id",
            "sha256",
            "split",
            "destination",
        ])

        for record in records:
            writer.writerow([
                record["image"].relative_to(source_dir).as_posix(),
                record["category"],
                record["label"],
                record["leaf_id"],
                record["sha256"],
                record["split"],
                record["destination"],
            ])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset", choices=DATASETS, required=True
    )
    parser.add_argument(
        "--source-dir", type=Path, required=True
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True
    )
    parser.add_argument(
        "--leaf-map", type=Path, required=True
    )
    parser.add_argument(
        "--apply", action="store_true"
    )
    parser.add_argument(
        "--mapped-only",
        action="store_true",
        help="Exclude images without a verified leaf ID."
    )  

    args = parser.parse_args()

    leaf_map = json.loads(
        args.leaf_map.read_text(encoding="utf-8")
    )

    records = collect_images(
        args.source_dir,
        DATASETS[args.dataset],
        leaf_map,
        mapped_only=args.mapped_only,
    )

    records = split_groups(records)

    print(f"\nTotal images: {len(records)}")

    if args.apply:
        save_dataset(
            records,
            args.source_dir,
            args.output_dir,
        )

        print(f"Dataset saved to: {args.output_dir}")
    else:
        print("Dry run: no files were copied.")


if __name__ == "__main__":
    main()