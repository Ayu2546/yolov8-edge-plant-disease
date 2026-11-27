import argparse
import csv
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


MODEL_SIZES = ["n", "s", "m", "l", "x"]
PRECISIONS = ["fp32", "int8"]

INPUT_SHAPE = (1, 3, 224, 224)


def find_models(model_dir, target_model=None, target_precision=None):
    """Find YOLOv8 classification ONNX models."""
    models = []
    missing = []

    for size in MODEL_SIZES:
        if target_model is not None and size != target_model:
            continue

        for precision in PRECISIONS:
            if (
                target_precision is not None
                and precision != target_precision
            ):
                continue

            model_path = (
                model_dir
                / f"yolov8{size}-cls"
                / "weights"
                / f"best_{precision}.onnx"
            )

            if model_path.is_file():
                models.append((size, precision, model_path))
            else:
                missing.append(str(model_path))

    if missing:
        raise FileNotFoundError(
            "Missing ONNX models:\n" + "\n".join(missing)
        )

    return models


def run_vcgencmd(command):
    """Execute a Raspberry Pi vcgencmd command."""
    try:
        return subprocess.check_output(
            ["vcgencmd", command],
            text=True,
            timeout=3,
        ).strip()
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return None


def get_cpu_temperature():
    """Get CPU temperature in degrees Celsius."""
    output = run_vcgencmd("measure_temp")

    if output is None:
        return None

    try:
        return float(output.split("=")[1].split("'")[0])
    except (IndexError, ValueError):
        return None


def get_throttled():
    """Get Raspberry Pi throttling status."""
    output = run_vcgencmd("get_throttled")

    if output is None:
        return None

    try:
        return int(output.split("=")[1], 16)
    except (IndexError, ValueError):
        return None


def benchmark_model(
    model_path,
    warmup=20,
    runs=100,
    threads=4,
):
    """Measure ONNX Runtime inference latency."""

    # Configure ONNX Runtime
    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    # Validate model input
    input_info = session.get_inputs()[0]
    input_name = input_info.name

    if input_info.type != "tensor(float)":
        raise ValueError(
            f"Unsupported input type: {input_info.type}"
        )

    if len(input_info.shape) != len(INPUT_SHAPE):
        raise ValueError(
            f"Unexpected input shape: {input_info.shape}"
        )

    for actual, expected in zip(
        input_info.shape,
        INPUT_SHAPE,
    ):
        if (
            isinstance(actual, int)
            and actual > 0
            and actual != expected
        ):
            raise ValueError(
                f"Unexpected input shape: {input_info.shape}"
            )

    # Prepare fixed input data
    rng = np.random.default_rng(42)
    input_data = rng.random(INPUT_SHAPE).astype(np.float32)

    inputs = {input_name: input_data}

    # Record system status before measurement
    start_temp = get_cpu_temperature()
    throttled_before = get_throttled()

    # Warm-up
    for _ in range(warmup):
        session.run(None, inputs)

    # Measure inference latency
    times = []

    for _ in range(runs):
        start = time.perf_counter()

        session.run(None, inputs)

        elapsed_ms = (time.perf_counter() - start) * 1000
        times.append(elapsed_ms)

    # Record system status after measurement
    end_temp = get_cpu_temperature()
    throttled_after = get_throttled()

    # Calculate statistics
    results = {
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times, ddof=1)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "size_mb": model_path.stat().st_size / 1_000_000,
        "start_temp_c": start_temp,
        "end_temp_c": end_temp,
        "throttled_before": (
            hex(throttled_before)
            if throttled_before is not None
            else None
        ),
        "throttled_after": (
            hex(throttled_after)
            if throttled_after is not None
            else None
        ),
    }

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark YOLOv8 ONNX inference on Raspberry Pi"
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing YOLOv8 models",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output CSV file",
    )

    parser.add_argument(
        "--model",
        choices=MODEL_SIZES,
        default=None,
        help="Model size: n, s, m, l, or x",
    )

    parser.add_argument(
        "--precision",
        choices=PRECISIONS,
        default=None,
        help="Model precision: fp32 or int8",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Number of warm-up iterations",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=100,
        help="Number of measurement iterations",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Number of CPU threads",
    )

    args = parser.parse_args()

    if args.warmup < 0 or args.runs < 2 or args.threads < 1:
        parser.error(
            "warmup must be >= 0, runs >= 2, and threads >= 1"
        )

    # Find models
    models = find_models(
        args.model_dir,
        target_model=args.model,
        target_precision=args.precision,
    )

    print(f"Found {len(models)} ONNX model(s).")
    print(f"ONNX Runtime version: {ort.__version__}")
    print(f"Warm-up iterations: {args.warmup}")
    print(f"Measurement iterations: {args.runs}")
    print(f"CPU threads: {args.threads}")
    print("-" * 60)

    results = []

    # Benchmark models
    for size, precision, model_path in models:
        model_name = f"yolov8{size}-cls"

        print(f"Benchmarking: {model_name} ({precision})")

        metrics = benchmark_model(
            model_path,
            warmup=args.warmup,
            runs=args.runs,
            threads=args.threads,
        )

        result = {
            "model": model_name,
            "precision": precision,
            **metrics,
        }

        results.append(result)

        print(f"  Mean:   {metrics['mean_ms']:.3f} ms")
        print(f"  Median: {metrics['median_ms']:.3f} ms")
        print(f"  Std:    {metrics['std_ms']:.3f} ms")
        print(f"  P95:    {metrics['p95_ms']:.3f} ms")
        print(f"  Size:   {metrics['size_mb']:.2f} MB")

        print(f"  Start temp: {metrics['start_temp_c']} C")
        print(f"  End temp:   {metrics['end_temp_c']} C")

        print(
            f"  Throttled before: "
            f"{metrics['throttled_before']}"
        )
        print(
            f"  Throttled after:  "
            f"{metrics['throttled_after']}"
        )

        if metrics["throttled_after"] not in (None, "0x0"):
            print(
                "  WARNING: Throttling or temperature-limit "
                "flags are recorded. Check the measurement."
            )

        print("-" * 60)

    # Save results
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"Benchmark completed: {len(results)} model(s)")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()

