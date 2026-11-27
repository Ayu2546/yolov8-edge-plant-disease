"""Run randomized, temperature-controlled YOLOv8 ONNX latency sessions.

Place next to benchmark_inference.py; run from the repository root.
Only the Python standard library and Raspberry Pi's vcgencmd are required.
"""

import argparse
import csv
import json
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODELS = ("n", "s", "m", "l", "x")
PRECISIONS = ("fp32", "int8")
# Bits 0–3: current undervoltage, frequency cap, throttling, soft temp limit.
# Bits 16–19: corresponding sticky flags since boot.
THROTTLE_MASK = 0xF000F
META = ["set", "order", "requested_model", "requested_precision",
        "started_at_utc", "start_temp_c", "end_temp_c",
        "throttled_before", "throttled_after"]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("must be finite and > 0")
    return number


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path("runs/classify"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("results") / datetime.now().strftime("latency_%Y%m%d_%H%M%S"))
    p.add_argument("--benchmark-script", type=Path,
                   default=Path(__file__).resolve().with_name("benchmark_inference.py"))
    p.add_argument("--sets", type=positive_int, default=5)
    p.add_argument("--warmup", type=nonnegative_int, default=20)
    p.add_argument("--runs", type=positive_int, default=100)
    p.add_argument("--threads", type=positive_int, default=4)
    p.add_argument("--max-start-temp", type=positive_float, default=40.0)
    p.add_argument("--cooldown-timeout", type=positive_float, default=600)
    p.add_argument("--poll-interval", type=positive_float, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def vcgencmd(command):
    return subprocess.check_output(["vcgencmd", command], text=True, timeout=10).strip()


def temperature():
    match = re.fullmatch(r"temp=(-?\d+(?:\.\d+)?)'C", vcgencmd("measure_temp"))
    if not match:
        raise RuntimeError("Unexpected vcgencmd measure_temp output")
    return float(match.group(1))


def throttled():
    match = re.fullmatch(r"throttled=(0x[0-9a-fA-F]+)", vcgencmd("get_throttled"))
    if not match:
        raise RuntimeError("Unexpected vcgencmd get_throttled output")
    return int(match.group(1), 16)


def require_clean_flags(flags):
    if flags & THROTTLE_MASK:
        raise RuntimeError(
            f"Power/thermal flags detected: {flags:#x}. "
            "Stop, inspect cooling/power supply, reboot, and verify flags are clear. "
            "Use a new output directory for a fresh campaign."
        )


def wait_for_cooling(args):
    deadline = time.monotonic() + args.cooldown_timeout
    while True:
        require_clean_flags(throttled())
        temp = temperature()
        if temp <= args.max_start_temp:
            return temp
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Cooldown timed out at {temp:.1f} C "
                               f"(target <= {args.max_start_temp:.1f} C)")
        print(f"  Cooling: {temp:.1f} C (target <= {args.max_start_temp:.1f} C)", flush=True)
        time.sleep(min(args.poll_interval, remaining))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def append_summary(path, metadata, raw_path):
    with raw_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        raw_fields = reader.fieldnames
    if not raw_fields or len(rows) != 1 or None in rows[0] or any(v is None for v in rows[0].values()):
        raise RuntimeError(f"Expected exactly one complete CSV data row: {raw_path}")
    if len(set(raw_fields)) != len(raw_fields):
        raise RuntimeError(f"Duplicate CSV column names: {raw_path}")
    # Prefix any existing benchmark fields that collide with wrapper metadata.
    names = [f"benchmark_{key}" if key in META else key for key in raw_fields]
    fields = META + names
    if len(set(fields)) != len(fields):
        raise RuntimeError("Conflicting summary column names")
    row = dict(metadata)
    row.update(zip(names, (rows[0][key] for key in raw_fields)))
    exists = path.exists()
    if exists:
        with path.open(newline="", encoding="utf-8") as f:
            if next(csv.reader(f), None) != fields:
                raise RuntimeError("Benchmark CSV columns changed during campaign")
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    if not args.benchmark_script.is_file():
        raise FileNotFoundError(args.benchmark_script)
    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)
    # Start with clean sticky flags so a transient event during any session
    # can be detected afterwards, without polling during inference.
    require_clean_flags(throttled())
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    conditions = [(model, precision) for model in MODELS for precision in PRECISIONS]
    plan = []
    for set_no in range(1, args.sets + 1):
        order = conditions.copy()
        rng.shuffle(order)
        plan.extend({"set": set_no, "order": i, "model": model, "precision": precision}
                    for i, (model, precision) in enumerate(order, 1))
    write_json(root / "plan.json", {"created_at_utc": utc_now(), "arguments": vars(args),
                                    "python": sys.executable, "sessions": plan})
    summary = root / "summary.csv"
    total = len(plan)
    for index, session in enumerate(plan, 1):
        model, precision = session["model"], session["precision"]
        name = f"set{session['set']:02d}_{session['order']:02d}_yolov8{model}_{precision}"
        raw = root / f"{name}.csv"
        log = root / f"{name}.log"
        status = root / f"{name}.json"
        info = {**session, "status": "pending"}
        print(f"\n[{index}/{total}] Set {session['set']}: yolov8{model}-cls ({precision})", flush=True)
        try:
            wait_for_cooling(args)
            before = throttled()
            require_clean_flags(before)
            start_temp = temperature()
            if start_temp > args.max_start_temp:
                # Temperature may have drifted between the two checks.
                start_temp = wait_for_cooling(args)
                before = throttled()
                require_clean_flags(before)
            metadata = {"set": session["set"], "order": session["order"],
                        "requested_model": model, "requested_precision": precision,
                        "started_at_utc": utc_now(), "start_temp_c": start_temp,
                        "throttled_before": hex(before)}
            cmd = [sys.executable, "-u", str(args.benchmark_script.resolve()),
                   "--model-dir", str(args.model_dir.resolve()), "--model", model,
                   "--precision", precision, "--output", str(raw),
                   "--warmup", str(args.warmup), "--runs", str(args.runs),
                   "--threads", str(args.threads)]
            info.update(metadata, command=cmd, status="running")
            write_json(status, info)
            with log.open("w", encoding="utf-8") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
            # No temperature/flag polling while inference is running.
            after = throttled()
            end_temp = temperature()
            metadata.update(end_temp_c=end_temp, throttled_after=hex(after))
            info.update(metadata, returncode=proc.returncode)
            print(log.read_text(encoding="utf-8", errors="replace"), end="", flush=True)
            print(f"  CPU: {start_temp:.1f} -> {end_temp:.1f} C; flags: {before:#x} -> {after:#x}")
            require_clean_flags(after)
            if proc.returncode != 0:
                raise RuntimeError(f"Benchmark exited with code {proc.returncode}; see {log}")
            append_summary(summary, metadata, raw)
            info.update(status="valid", finished_at_utc=utc_now())
            write_json(status, info)
        except (Exception, KeyboardInterrupt) as exc:
            info.update(status="failed", error=str(exc) or type(exc).__name__, finished_at_utc=utc_now())
            write_json(status, info)
            raise
    print(f"\nCompleted {total} valid sessions.\nSummary: {summary}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Existing session files are retained.")
