from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics.data.augment import classify_transforms


MODEL_DIR = Path("runs/classify/yolov8n-cls/weights")
IMAGE_PATH = Path("data/strawberry/test/healthy")

MODEL_PATHS = {
    "FP32": MODEL_DIR / "best_fp32.onnx",
    "INT8": MODEL_DIR / "best_int8.onnx",
}


def main():
    # Select one image for inference.
    image_path = sorted(IMAGE_PATH.glob("*.JPG"))[0]

    # Preprocess the image.
    image = Image.open(image_path).convert("RGB")
    transform = classify_transforms(size=224)
    input_data = transform(image).unsqueeze(0).numpy()
    input_data = input_data.astype(np.float32)

    print(f"Image: {image_path}")

    # Run inference with each model.
    for precision, model_path in MODEL_PATHS.items():
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: input_data})

        probabilities = outputs[0][0]
        predicted_class = int(np.argmax(probabilities))

        print(f"\nModel: {precision}")
        print(f"Predicted class index: {predicted_class}")
        print(f"Probabilities: {probabilities}")


if __name__ == "__main__":
    main()
