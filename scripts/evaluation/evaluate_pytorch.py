import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--dataset",
        choices=["strawberry", "strawberry_v2", "tomato"],
        required=True,
    )

    args = parser.parse_args()

    model_name = Path(args.model).stem
    data_dir = Path("data") / args.dataset

    model_path = (
        Path("runs/classify")
        / args.dataset
        / model_name
        / "weights"
        / "best.pt"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not (data_dir / "test").is_dir():
        raise FileNotFoundError(data_dir / "test")

    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(data_dir.resolve()),
        split="test",
        imgsz=224,
        batch=32,
        device=0,
        workers=8,
        plots=True,
        project=str(
            Path("runs/evaluate/pytorch")
            / args.dataset
        ),
        name=f"{model_name}-test",
    )

    accuracy = float(metrics.top1)

    print(f"Top-1 Accuracy: {accuracy:.4%}")

    # Save accuracy without duplicating model entries.
    output_path = (
        Path("results")
        / args.dataset
        / "accuracy_pytorch.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = ["model", "top1_accuracy"]

    results = {}

    if output_path.is_file():
        with output_path.open(
            "r", encoding="utf-8", newline=""
        ) as f:
            for row in csv.DictReader(f):
                results[row["model"]] = row

    results[model_name] = {
        "model": model_name,
        "top1_accuracy": accuracy,
    }

    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results.values())

    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()