from ultralytics import YOLO

model = YOLO("runs/classify/yolov8n-cls/weights/best.pt")

model.export(
    format="onnx",
    imgsz=224,
    batch=1,
    quantize=8,
    data="data/strawberry",
    split="val",
)