import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

# Import preprocessing from the validation script.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "validation")
)
from check_inference import preprocess_image


MODELS = ["n", "s", "m", "l", "x"]
PRECISIONS = ["FP32", "INT8"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def evaluate(session, image_paths, labels):
    input_name = session.get_inputs()[0].name
    predictions = []

    for image_path in image_paths:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            input_data = preprocess_image(image, size=224)

        outputs = session.run(
            None, {input_name: input_data}
        )
        predictions.append(int(np.argmax(outputs[0][0])))

    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    correct = predictions == labels

    return {
        "accuracy": float(correct.mean()),
        "correct": int(correct.sum()),
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=MODELS,
        default=None,
        help="Evaluate a specific model (default: all models).",
    )
    args = parser.parse_args()

    models = [args.model] if args.model else MODELS
    test_dir = Path("data/strawberry/test")

    # Verify class indices against model metadata.
    classes = {
        "diseased": 0,
        "healthy": 1,
    }

    image_paths = []
    labels = []

    for class_name, class_index in classes.items():
        class_dir = test_dir / class_name

        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                image_paths.append(path)
                labels.append(class_index)

    if not image_paths:
        raise RuntimeError("No test images found.")

    results = []

    for model in models:
        model_dir = Path(
            f"runs/classify/yolov8{model}-cls/weights"
        )

        for precision in PRECISIONS:
            model_path = model_dir / (
                f"best_{precision.lower()}.onnx"
            )

            if not model_path.is_file():
                raise FileNotFoundError(model_path)

            session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )

            metrics = evaluate(
                session, image_paths, labels
            )

            predictions = metrics["predictions"]
            labels_array = np.asarray(labels)

            per_class = {}
            for class_name, class_index in classes.items():
                mask = labels_array == class_index
                per_class[class_name] = float(
                    (predictions[mask] == labels_array[mask]).mean()
                )

            result = {
                "model": f"yolov8{model}",
                "precision": precision,
                "total": len(labels),
                "correct": metrics["correct"],
                "accuracy": metrics["accuracy"],
                "healthy_accuracy": per_class["healthy"],
                "diseased_accuracy": per_class["diseased"],
            }
            results.append(result)

            print(
                f"{result['model']} {precision}: "
                f"Accuracy={result['accuracy']:.4%}"
            )

    output_path = Path("results/accuracy.csv")
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "precision",
                "total",
                "correct",
                "accuracy",
                "healthy_accuracy",
                "diseased_accuracy",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
