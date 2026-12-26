import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


MODELS = ["n", "s", "m", "l", "x"]
PRECISIONS = ["FP32", "INT8"]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODELS,
        default=None,
    )

    parser.add_argument(
        "--dataset",
        choices=["strawberry", "tomato"],
        default="strawberry",
    )

    parser.add_argument(
        "--precision",
        type=str.upper,
        choices=PRECISIONS,
        default=None,
    )

    args = parser.parse_args()

    models = [args.model] if args.model else MODELS
    precisions = (
        [args.precision] if args.precision else PRECISIONS
    )

    for model_name in models:
        model_dir = Path(
            f"runs/classify/{args.dataset}/"
            f"yolov8{model_name}-cls/weights"
        )

        if args.dataset == "strawberry" and not model_dir.is_dir():
            model_dir = Path(
                f"runs/classify/yolov8{model_name}-cls/weights"
            )

        for precision in precisions:
            model_path = model_dir / (
                f"best_{precision.lower()}.onnx"
            )

            if not model_path.is_file():
                raise FileNotFoundError(model_path)

            model = onnx.load(str(model_path))
            onnx.checker.check_model(model)

            session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )

            input_info = session.get_inputs()[0]
            output_info = session.get_outputs()[0]

            print(f"Model: {model_path}")
            print(f"Input: {input_info.shape}")
            print(f"Input type: {input_info.type}")
            print(f"Output: {output_info.shape}")
            print(f"Output type: {output_info.type}")

            # Verify the input and output interfaces.
            if input_info.shape != [1, 3, 224, 224]:
                raise ValueError("Unexpected input shape.")

            if output_info.shape != [1, 2]:
                raise ValueError("Unexpected output shape.")

            if input_info.type != "tensor(float)":
                raise ValueError("Unexpected input type.")

            # Test inference using a dummy input.
            dummy_input = np.zeros(
                (1, 3, 224, 224),
                dtype=np.float32,
            )

            outputs = session.run(
                None,
                {input_info.name: dummy_input},
            )

            if outputs[0].shape != (1, 2):
                raise ValueError("Invalid output shape.")

            if not np.isfinite(outputs[0]).all():
                raise ValueError("Invalid output values.")

            print("Model loaded successfully.")
            print("Inference check passed.")
            print()


if __name__ == "__main__":
    main()