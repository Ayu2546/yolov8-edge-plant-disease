import onnx
import onnxruntime as ort

model_paths = [
    "runs/classify/yolov8n-cls/weights/best_fp32.onnx",
    "runs/classify/yolov8n-cls/weights/best_int8.onnx",
]

for model_path in model_paths:
    model = onnx.load(model_path)
    onnx.checker.check_model(model)

    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"],
    )

    print(f"Model: {model_path}")
    print(f"Input: {session.get_inputs()[0].shape}")
    print(f"Output: {session.get_outputs()[0].shape}")
    print("Model loaded successfully.")
    print()