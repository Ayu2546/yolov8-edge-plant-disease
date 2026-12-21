import argparse
from pathlib import Path

from ultralytics import YOLO

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    type=str,
    choices=["n", "s", "m", "l", "x"],
    required=True,
)

parser.add_argument(
    "--dataset",
    choices=["strawberry", "strawberry_v2", "tomato"],
    required=True,
)

args = parser.parse_args()

data_dir = Path("data") / args.dataset

model_path = (
    Path("runs/classify")
    / args.dataset
    / f"yolov8{args.model}-cls"
    / "weights"
    / "best.pt"
)

if not model_path.is_file():
    raise FileNotFoundError(f"Model not found: {model_path}")

if not (data_dir / "train").is_dir():
    raise FileNotFoundError(data_dir / "train")

model = YOLO(str(model_path))

exported_path = model.export(
    format="onnx",
    imgsz=224,
    batch=1,
    quantize=8,
    data=str(data_dir.resolve()),
    split="train",
)

exported_path = Path(exported_path)
output_path = exported_path.with_name("best_int8.onnx")

if exported_path != output_path:
    exported_path.replace(output_path)

print(f"Exported: {output_path}")