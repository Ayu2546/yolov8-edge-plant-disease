from pathlib import Path
import pandas as pd


# Directory paths
ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "analysis"

# Benchmark directories
BENCHMARK_RUNS = {
    "strawberry": (
        "strawberry_20261229_030310",
        "strawberry_20261229_035534",
    ),
    "tomato": (
        "tomato_20261229_025005",
        "tomato_20261229_034032",
    ),
}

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

ACCURACY_COLUMNS = [
    "total",
    "correct",
    "accuracy",
    "healthy_accuracy",
    "diseased_accuracy",
]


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
        raise ValueError(
            f"{name}: missing model or precision"
        )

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


def load_accuracy(dataset):
    """Load ONNX accuracy results for each model."""

    paths = {
        (model, precision): (
            RESULTS_DIR / dataset
            / f"accuracy_{precision.lower()}_{model}.csv"
        )
        for model in MODELS
        for precision in PRECISIONS
    }

    missing = [
        path for path in paths.values()
        if not path.is_file()
    ]

    # Allow unavailable Strawberry accuracy results
    if dataset == "strawberry" and len(missing) == len(paths):
        print("[PENDING] Strawberry ONNX accuracy")

        return EXPECTED.to_frame(index=False).assign(
            **{
                col: float("nan")
                for col in ACCURACY_COLUMNS
            }
        )

    if missing:
        raise FileNotFoundError(
            f"{dataset}: missing accuracy files: {missing}"
        )

    frames = []

    for key, path in paths.items():
        df = normalize(pd.read_csv(path))

        if len(df) != 1 or tuple(df.iloc[0][KEYS]) != key:
            raise ValueError(
                f"Unexpected accuracy record: {path}"
            )

        frames.append(df[KEYS + ACCURACY_COLUMNS])

    accuracy = pd.concat(
        frames,
        ignore_index=True,
    )

    validate(accuracy, 1, f"{dataset} accuracy")

    # Validate accuracy measurements
    if accuracy[ACCURACY_COLUMNS].isna().any().any():
        raise ValueError(
            f"{dataset}: missing accuracy measurements"
        )

    if (
        not accuracy["total"].gt(0).all()
        or accuracy["total"].nunique() != 1
        or not accuracy["correct"].ge(0).all()
        or not accuracy["correct"].le(
            accuracy["total"]
        ).all()
        or not accuracy[ACCURACY_COLUMNS[2:]].apply(
            lambda col: col.between(0, 1)
        ).all().all()
        or not (
            accuracy["accuracy"]
            - accuracy["correct"] / accuracy["total"]
        ).abs().le(1e-9).all()
    ):
        raise ValueError(
            f"{dataset}: invalid accuracy measurements"
        )

    return accuracy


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

    columns = list(metrics)

    # Validate resource measurements
    if (
        fp32[columns].isna().any().any()
        or int8[columns].isna().any().any()
    ):
        raise ValueError(
            "Missing FP32 or INT8 resource measurements"
        )

    if (
        not fp32[columns].gt(0).all().all()
        or not int8[columns].gt(0).all().all()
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


def analyze_dataset(dataset, latency_run, memory_run):
    """Analyze experimental results for one dataset."""

    print(f"\n=== {dataset.upper()} ===")

    # 1. Load experimental results
    accuracy = load_accuracy(dataset)

    latency = normalize(
        pd.read_csv(
            RESULTS_DIR / "latency"
            / latency_run / "summary.csv"
        )
    )

    memory = normalize(
        pd.read_csv(
            RESULTS_DIR / "memory"
            / memory_run / "summary.csv"
        )
    )

    # 2. Validate experimental results
    validate(
        latency,
        len(EXPECTED_SETS),
        f"{dataset} latency",
    )

    validate(
        memory,
        len(EXPECTED_SETS),
        f"{dataset} memory",
    )

    validate_model_sizes(latency, memory)

    for name, df, columns in [
        ("Latency", latency, [
            "mean_ms",
            "median_ms",
            "p95_ms",
        ]),
        ("Memory", memory, [
            "peak_rss_mib",
        ]),
    ]:
        if not df[columns].gt(0).all().all():
            raise ValueError(
                f"{dataset}: invalid {name} measurements"
            )

    # 3. Aggregate benchmark results
    latency_summary = aggregate_latency(latency)
    memory_summary = aggregate_memory(memory)

    # 4. Merge and sort experimental results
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
        .set_index(KEYS)
        .reindex(EXPECTED)
        .reset_index()
    )

    # 5. Validate resource measurements
    resource_columns = [
        col for col in summary.columns
        if col not in KEYS + ACCURACY_COLUMNS
    ]

    if summary[resource_columns].isna().any().any():
        raise ValueError(
            f"{dataset}: missing resource measurements"
        )

    # 6. Calculate quantization effects
    effects = calculate_quantization_effects(summary)

    # 7. Add dataset labels
    summary.insert(0, "dataset", dataset)
    effects.insert(0, "dataset", dataset)

    return summary, effects


def main():
    """Analyze experimental results for all datasets."""

    print("Analyzing experimental results...")

    summaries = []
    all_effects = []

    # 1. Analyze each dataset
    for dataset, (latency_run, memory_run) in BENCHMARK_RUNS.items():
        summary, effects = analyze_dataset(
            dataset,
            latency_run,
            memory_run,
        )

        summaries.append(summary)
        all_effects.append(effects)

    # 2. Combine results
    summary = pd.concat(
        summaries,
        ignore_index=True,
    )

    effects = pd.concat(
        all_effects,
        ignore_index=True,
    )

    # Preserve integers while allowing missing values
    summary[["total", "correct"]] = summary[
        ["total", "correct"]
    ].astype("Int64")

    # 3. Validate record counts
    if len(summary) != 20:
        raise ValueError(
            "Invalid number of experimental records"
        )

    if len(effects) != 10:
        raise ValueError(
            "Invalid number of quantization effect records"
        )

    # 4. Create the output directory
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = OUTPUT_DIR / "summary.csv"

    effects_path = (
        OUTPUT_DIR / "quantization_effects.csv"
    )

    # 5. Save experimental results
    summary.to_csv(
        summary_path,
        index=False,
    )

    effects.to_csv(
        effects_path,
        index=False,
    )

    # 6. Display experimental results
    print("\n=== Experimental Results ===\n")

    print(
        summary.round(4).to_string(index=False)
    )

    print(f"\n[OK] Saved: {summary_path}")
    print(f"[OK] Summary: {len(summary)} rows")

    # 7. Display quantization effects
    print("\n=== Quantization Effects ===\n")

    print(
        effects.round(4).to_string(index=False)
    )

    print(f"\n[OK] Saved: {effects_path}")
    print(f"[OK] Quantization effects: {len(effects)} rows")


if __name__ == "__main__":
    main()
