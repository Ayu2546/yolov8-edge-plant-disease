from pathlib import Path

import pandas as pd


# Directory paths
ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "analysis"

# Model configurations
MODELS = [
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolov8x",
]

PRECISIONS = ["FP32", "INT8"]
KEYS = ["model", "precision"]

EXPECTED_SETS = {1, 2, 3, 4, 5}

EXPECTED = pd.MultiIndex.from_product(
    [MODELS, PRECISIONS],
    names=KEYS,
)


def normalize(df):
    """Normalize model names and precision labels."""
    df = df.copy()

    df["model"] = (
        df["model"]
        .str.strip()
        .str.lower()
        .str.replace("-cls", "", regex=False)
    )

    df["precision"] = (
        df["precision"]
        .str.strip()
        .str.upper()
    )

    return df


def validate(df, expected_rows, name):
    """Validate model combinations and measurement counts."""
    if df[KEYS].isna().any().any():
        raise ValueError(f"{name}: missing model or precision")

    counts = df.groupby(KEYS).size()

    if set(counts.index) != set(EXPECTED):
        raise ValueError(
            f"{name}: unexpected model combinations"
        )

    if not counts.eq(expected_rows).all():
        raise ValueError(
            f"{name}: invalid measurement counts"
        )

    if expected_rows == len(EXPECTED_SETS):
        sets = df.groupby(KEYS)["set"].agg(set)

        if not sets.map(
            lambda x: x == EXPECTED_SETS
        ).all():
            raise ValueError(
                f"{name}: invalid measurement sets"
            )

    print(f"[OK] {name}: {len(df)} records validated")


def validate_model_sizes(latency, memory):
    """Check model size consistency across all sessions."""
    combined = pd.concat(
        [latency, memory],
        ignore_index=True,
    )

    if combined["size_mb"].isna().any():
        raise ValueError("Missing model sizes")

    if not combined["size_mb"].gt(0).all():
        raise ValueError("Invalid model sizes")

    sizes = combined.groupby(KEYS)["size_mb"]

    if not sizes.nunique(dropna=False).eq(1).all():
        raise ValueError("Inconsistent model sizes")

    print("[OK] Model sizes validated")


def aggregate_latency(latency):
    """Aggregate latency statistics across five sessions."""
    return (
        latency.groupby(KEYS)
        .agg(
            size_mb=("size_mb", "first"),
            latency_mean_ms=("mean_ms", "mean"),
            latency_std_ms=("mean_ms", "std"),
            latency_median_avg_ms=("median_ms", "mean"),
            latency_p95_avg_ms=("p95_ms", "mean"),
        )
        .reset_index()
    )


def aggregate_memory(memory):
    """Aggregate peak RSS across five sessions."""
    return (
        memory.groupby(KEYS)
        .agg(
            peak_rss_mean_mib=("peak_rss_mib", "mean"),
            peak_rss_std_mib=("peak_rss_mib", "std"),
            peak_rss_max_mib=("peak_rss_mib", "max"),
        )
        .reset_index()
    )


def calculate_quantization_effects(summary):
    """Calculate the effects of INT8 quantization."""

    fp32 = (
        summary[summary["precision"] == "FP32"]
        .set_index("model")
        .reindex(MODELS)
    )

    int8 = (
        summary[summary["precision"] == "INT8"]
        .set_index("model")
        .reindex(MODELS)
    )

    metrics = {
        "size_mb": "size_reduction_pct",
        "latency_mean_ms": "latency_reduction_pct",
        "peak_rss_mean_mib": "memory_reduction_pct",
    }

    columns = [*metrics, "accuracy"]

    # Validate measurements
    if (
        fp32[columns].isna().any().any()
        or int8[columns].isna().any().any()
    ):
        raise ValueError("Missing FP32 or INT8 measurements")

    if (
        not fp32[list(metrics)].gt(0).all().all()
        or not int8[list(metrics)].gt(0).all().all()
    ):
        raise ValueError("Invalid resource measurements")

    effects = pd.DataFrame(index=fp32.index)

    # Calculate reduction rates
    for metric, output_column in metrics.items():
        effects[output_column] = (
            1 - int8[metric] / fp32[metric]
        ) * 100

    # Calculate inference speedup
    effects["speedup"] = (
        fp32["latency_mean_ms"]
        / int8["latency_mean_ms"]
    )

    # Calculate accuracy change in percentage points
    effects["accuracy_change_pp"] = (
        int8["accuracy"] - fp32["accuracy"]
    ) * 100

    return effects.reset_index()


def main():
    print("Analyzing experimental results...\n")

    # 1. Load experimental results
    accuracy = normalize(
        pd.read_csv(
            RESULTS_DIR / "accuracy.csv"
        )
    )

    latency = normalize(
        pd.read_csv(
            RESULTS_DIR / "latency" / "summary.csv"
        )
    )

    memory = normalize(
        pd.read_csv(
            RESULTS_DIR / "memory" / "summary.csv"
        )
    )

    # 2. Validate experimental results
    validate(accuracy, 1, "Accuracy")
    validate(latency, len(EXPECTED_SETS), "Latency")
    validate(memory, len(EXPECTED_SETS), "Memory")

    validate_model_sizes(latency, memory)

    for name, df, columns in [
        ("Accuracy", accuracy, [
            "total",
            "correct",
            "accuracy",
            "healthy_accuracy",
            "diseased_accuracy",
        ]),
        ("Latency", latency, [
            "mean_ms",
            "median_ms",
            "p95_ms",
        ]),
        ("Memory", memory, [
            "peak_rss_mib",
        ]),
    ]:
        if df[columns].isna().any().any():
            raise ValueError(f"{name}: missing measurements")

    # 3. Aggregate latency and memory results
    latency_summary = aggregate_latency(latency)
    memory_summary = aggregate_memory(memory)

    # 4. Merge experimental results
    summary = (
        accuracy
        .merge(
            latency_summary,
            on=KEYS,
            validate="one_to_one",
        )
        .merge(
            memory_summary,
            on=KEYS,
            validate="one_to_one",
        )
    )

    # 5. Sort by model size and precision
    summary = (
        summary.set_index(KEYS)
        .reindex(EXPECTED)
        .reset_index()
    )

    # 6. Validate the final summary
    if summary.isna().any().any():
        raise ValueError(
            "Missing values in final summary"
        )

    if len(summary) != len(EXPECTED):
        raise ValueError(
            "Invalid number of models in final summary"
        )

    # 7. Save the aggregated results
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / "summary.csv"

    summary.to_csv(
        output_path,
        index=False,
    )

    # 8. Display the aggregated results
    print("\n=== Experimental Results ===\n")

    print(
        summary.round(4).to_string(index=False)
    )

    print(f"\n[OK] Saved: {output_path}")
    print(f"[OK] Total models: {len(summary)}")

    # 9. Calculate quantization effects
    effects = calculate_quantization_effects(summary)

    # 10. Save quantization effects
    effects_path = OUTPUT_DIR / "quantization_effects.csv"

    effects.to_csv(effects_path, index=False)

    # 11. Display quantization effects
    print("\n=== Quantization Effects ===\n")

    print(effects.round(4).to_string(index=False))

    print(f"\n[OK] Saved: {effects_path}")


if __name__ == "__main__":
    main()