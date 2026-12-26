import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["n", "s", "m", "l", "x"],
        required=True,
    )

    parser.add_argument(
        "--dataset",
        choices=["strawberry", "strawberry_v2", "tomato"],
        required=True,
    )

    args = parser.parse_args()

    model_path = (
        Path("runs/classify")
        / args.dataset
        / f"yolov8{args.model}-cls"
        / "weights"
        / "best.pt"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    output_path = model_path.with_name("best_fp32.onnx")

    if output_path.exists():
        raise FileExistsError(output_path)

    model = YOLO(str(model_path))

    exported_path = model.export(
        format="onnx",
        imgsz=224,
        batch=1,
        quantize=32,
    )

    Path(exported_path).replace(output_path)

    print(f"Exported: {output_path}")


if __name__ == "__main__":
    main()