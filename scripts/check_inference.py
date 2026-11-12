import argparse
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image


def preprocess_image(image, size=224):
    """Preprocess an image for YOLOv8 classification."""
    width, height = image.size

    # Resize the shorter side to the target size.
    if width <= height:
        new_width = size
        new_height = int(size * height / width)
    else:
        new_height = size
        new_width = int(size * width / height)

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    # Center crop.
    left = int(round((new_width - size) / 2.0))
    top = int(round((new_height - size) / 2.0))

    image = image.crop(
        (left, top, left + size, top + size)
    )

    # Convert to a normalized float32 array.
    array = np.asarray(image, dtype=np.float32) / 255.0

    # HWC -> CHW -> NCHW
    array = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(array[None, ...])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        choices=["n", "s", "m", "l", "x"],
        required=True,
    )
    args = parser.parse_args()

    model_dir = Path(
        f"runs/classify/yolov8{args.model}-cls/weights"
    )
    image_dir = Path("data/strawberry/test/healthy")

    model_paths = {
        "FP32": model_dir / "best_fp32.onnx",
        "INT8": model_dir / "best_int8.onnx",
    }

    for model_path in model_paths.values():
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

    # Select one image for inference.
    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in
        {".jpg", ".jpeg", ".png"}
    ) if image_dir.is_dir() else []

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in: {image_dir}"
        )

    image_path = image_paths[0]

    # Preprocess the image.
    image = Image.open(image_path).convert("RGB")
    input_data = preprocess_image(image, size=224)

    print(f"Image: {image_path}")

    predictions = {}

    # Run inference with each model.
    for precision, model_path in model_paths.items():
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        input_name = session.get_inputs()[0].name
        outputs = session.run(
            None, {input_name: input_data}
        )

        scores = outputs[0][0]
        predicted_class = int(np.argmax(scores))

        predictions[precision] = predicted_class

        print(f"\nModel: {precision}")
        print(f"Predicted class index: {predicted_class}")
        print(f"Output scores: {scores}")

    print("\nComparison:")
    if predictions["FP32"] == predictions["INT8"]:
        print("Predictions match.")
    else:
        print("Predictions differ.")


if __name__ == "__main__":
    main()
