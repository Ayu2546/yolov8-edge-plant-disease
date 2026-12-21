import argparse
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
        default="strawberry",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    data_dir = Path("data") / args.dataset

    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)

    # Separate training results by dataset.
    project_dir = (
        Path("runs/classify") / args.dataset
    ).resolve()

    model = YOLO(args.model)

    model.train(
        data=str(data_dir.resolve()),
        epochs=args.epochs,
        imgsz=224,
        batch=args.batch,
        device=0,
        workers=args.workers,
        seed=42,
        project=str(project_dir),
        name=Path(args.model).stem,
    )


if __name__ == "__main__":
    main()