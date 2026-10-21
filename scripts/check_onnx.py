import argparse
from pathlib import Path
import onnx
import onnxruntime as ort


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

    model_paths = [
        model_dir / "best_fp32.onnx",
        model_dir / "best_int8.onnx",
    ]

    for model_path in model_paths:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        model = onnx.load(str(model_path))
        onnx.checker.check_model(model)

        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        print(f"Model: {model_path}")
        print(f"Input: {session.get_inputs()[0].shape}")
        print(f"Output: {session.get_outputs()[0].shape}")
        print("Model loaded successfully.")
        print()


if __name__ == "__main__":
    main()