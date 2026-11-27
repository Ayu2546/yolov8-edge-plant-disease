"""Measure peak RSS of a single YOLOv8 ONNX inference benchmark on Linux.

Uses GNU time to measure the existing benchmark_inference.py process, and
writes its single CSV row with peak_rss_kib and peak_rss_mib appended.
Compatible with run_benchmark.py --benchmark-script.
"""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("runs/classify"))
    parser.add_argument("--model", choices=("n", "s", "m", "l", "x"), required=True)
    parser.add_argument("--precision", choices=("fp32", "int8"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1 or args.threads < 1:
        parser.error("warmup must be >= 0; runs and threads must be >= 1")
    return args


def read_result(path, args):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    if (not fields or len(set(fields)) != len(fields) or len(rows) != 1
            or None in rows[0] or any(value is None for value in rows[0].values())):
        raise RuntimeError("Expected exactly one complete benchmark CSV row")
    row = rows[0]
    if row.get("model") != f"yolov8{args.model}-cls" or row.get("precision") != args.precision:
        raise RuntimeError("Benchmark CSV does not match the requested model/precision")
    if {"peak_rss_kib", "peak_rss_mib"}.intersection(fields):
        raise RuntimeError("Benchmark CSV already contains peak RSS columns")
    return fields, row


def main():
    args = parse_args()
    script = Path(__file__).resolve().with_name("benchmark_inference.py")
    timer = Path("/usr/bin/time")
    if not script.is_file():
        raise FileNotFoundError(script)
    if not timer.is_file():
        raise RuntimeError("GNU time is required: sudo apt install time")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="memory_benchmark_") as directory:
        temp = Path(directory)
        benchmark_csv = temp / "benchmark.csv"
        rss_file = temp / "rss.txt"

        # Time the inference process, not the outer automation process.
        command = [
            str(timer), "-f", "%M", "-o", str(rss_file), "--",
            sys.executable, "-u", str(script),
            "--model-dir", str(args.model_dir.resolve()),
            "--model", args.model,
            "--precision", args.precision,
            "--output", str(benchmark_csv),
            "--warmup", str(args.warmup),
            "--runs", str(args.runs),
            "--threads", str(args.threads),
        ]
        subprocess.run(command, check=True)

        # On Linux, GNU time reports maximum resident set size in KiB.
        peak_rss_kib = int(rss_file.read_text(encoding="utf-8").strip())
        if peak_rss_kib <= 0:
            raise RuntimeError("Invalid peak RSS measurement")
        peak_rss_mib = peak_rss_kib / 1024
        fields, row = read_result(benchmark_csv, args)
        row.update(peak_rss_kib=peak_rss_kib, peak_rss_mib=peak_rss_mib)

        with output.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields + ["peak_rss_kib", "peak_rss_mib"])
            writer.writeheader()
            writer.writerow(row)

    print(f"Peak RSS: {peak_rss_kib} KiB ({peak_rss_mib:.2f} MiB)", flush=True)
    print(f"Memory results saved to: {output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted.")
    except Exception as exc:
        sys.exit(f"ERROR: {exc}")

