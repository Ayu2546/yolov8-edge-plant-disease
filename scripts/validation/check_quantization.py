import argparse
from collections import Counter
from pathlib import Path
import onnx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        choices=["n", "s", "m", "l", "x"],
        required=True,
    )
    args = parser.parse_args()

    model_path = Path(
        f"runs/classify/yolov8{args.model}-cls/"
        "weights/best_int8.onnx"
    )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = onnx.load(str(model_path))

    operators = Counter(
        node.op_type for node in model.graph.node
    )

    print(f"Model: {model_path}")
    print("Operators:")
    for operator, count in sorted(operators.items()):
        print(f"  {operator}: {count}")


if __name__ == "__main__":
    main()