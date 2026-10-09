from pathlib import Path
from ultralytics import YOLO

model = YOLO("runs/classify/yolov8n-cls/weights/best.pt")

exported_path = model.export(
    format="onnx",
    imgsz=224,
    batch=1,
    quantize=32,
)

Path(exported_path).rename(
    Path(exported_path).with_name("best_fp32.onnx")
)