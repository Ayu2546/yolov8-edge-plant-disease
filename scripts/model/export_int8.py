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
args = parser.parse_args()

model_path = Path(
    f"runs/classify/yolov8{args.model}-cls/weights/best.pt"
)

if not model_path.is_file():
    raise FileNotFoundError(f"Model not found: {model_path}")

model = YOLO(str(model_path))

exported_path = model.export(
    format="onnx",
    imgsz=224,
    batch=1,
    quantize=8,
    data="data/strawberry",
    split="val",
)

exported_path = Path(exported_path)
output_path = exported_path.with_name("best_int8.onnx")

if exported_path != output_path:
    exported_path.replace(output_path)

print(f"Exported: {output_path}")