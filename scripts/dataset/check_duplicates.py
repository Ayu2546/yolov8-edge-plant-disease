import argparse
import hashlib
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()


def collect_hashes(data_dir: Path) -> dict[str, list[Path]]:
    """Collect file paths grouped by their SHA-256 hashes."""

    hashes = {}

    for file_path in sorted(data_dir.rglob("*")):
        if (
            file_path.is_file()
            and file_path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            hash_value = calculate_sha256(file_path)
            hashes.setdefault(hash_value, []).append(file_path)

    return hashes


def find_duplicates(
    hashes: dict[str, list[Path]]
) -> dict[str, list[Path]]:
    """Find SHA-256 hashes associated with multiple files."""

    return {
        hash_value: file_paths
        for hash_value, file_paths in hashes.items()
        if len(file_paths) > 1
    }


def main():
    """Check the dataset for duplicate images."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()

    data_dir = args.data_dir

    if not data_dir.is_dir():
        parser.error(f"Directory not found: {data_dir}")

    hashes = collect_hashes(data_dir)

    if not hashes:
        parser.error("No images found.")

    duplicates = find_duplicates(hashes)

    total_images = sum(len(paths) for paths in hashes.values())
    duplicate_count = sum(
        len(paths) - 1 for paths in duplicates.values()
    )

    print(f"Total images: {total_images}")
    print(f"Unique images: {len(hashes)}")
    print(f"Duplicate groups: {len(duplicates)}")
    print(f"Duplicate images: {duplicate_count}")

    if duplicates:
        print("\nDuplicate files found:")

        for hash_value, file_paths in duplicates.items():
            print(f"\nSHA-256: {hash_value}")

            for file_path in file_paths:
                print(f"  {file_path}")
    else:
        print("\nNo duplicate files found.")


if __name__ == "__main__":
    main()