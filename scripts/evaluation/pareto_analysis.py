from itertools import product
from math import isfinite
from pathlib import Path
import pandas as pd


# Directory paths
ROOT_DIR = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT_DIR / "results" / "analysis"
INPUT_PATH = ANALYSIS_DIR / "summary.csv"
OUTPUT_PATH = ANALYSIS_DIR / "pareto_results.csv"

# Experimental configurations
DATASETS = ["strawberry", "tomato"]

MODELS = [
    f"yolov8{size}" for size in "nsmlx"
]

PRECISIONS = ["FP32", "INT8"]

KEYS = ["dataset", "model", "precision"]

EXPECTED = set(
    product(DATASETS, MODELS, PRECISIONS)
)

# Optimization objectives
ACCURACY = "accuracy"

COST_METRICS = [
    "latency_mean_ms",
    "peak_rss_mean_mib",
    "size_mb",
]


def validate(df):
    """Validate experimental configurations and objective values."""

    df = df.copy()

    required = KEYS + [ACCURACY] + COST_METRICS
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df[KEYS].isna().any().any():
        raise ValueError(
            "Missing configuration labels"
        )

    if df.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate experimental configurations"
        )

    actual = set(
        df[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    if actual != EXPECTED:
        raise ValueError(
            f"Unexpected configurations: "
            f"missing={EXPECTED - actual}, "
            f"extra={actual - EXPECTED}"
        )

    for col in [ACCURACY] + COST_METRICS:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        )

    # Resource measurements must be positive and finite
    for col in COST_METRICS:
        if not (
            df[col].map(isfinite)
            & df[col].gt(0)
        ).all():
            raise ValueError(
                f"Invalid measurements: {col}"
            )

    # Missing accuracy is allowed
    accuracy = df[ACCURACY].dropna()

    if not (
        accuracy.map(isfinite)
        & accuracy.between(0, 1)
    ).all():
        raise ValueError(
            "Invalid classification accuracy"
        )

    print(
        f"[OK] {len(df)} configurations validated"
    )

    return df


def dominates(candidate, target):
    """Check whether the candidate Pareto-dominates the target."""

    # The candidate must be no worse in every objective
    no_worse = (
        candidate[ACCURACY] >= target[ACCURACY]
        and all(
            candidate[metric] <= target[metric]
            for metric in COST_METRICS
        )
    )

    # The candidate must be better in at least one objective
    strictly_better = (
        candidate[ACCURACY] > target[ACCURACY]
        or any(
            candidate[metric] < target[metric]
            for metric in COST_METRICS
        )
    )

    return no_worse and strictly_better


def analyze_dataset(df, dataset):
    """Determine Pareto-optimal configurations for one dataset."""

    result = df[
        df["dataset"] == dataset
    ].copy()

    result = result.reset_index(drop=True)

    # Avoid definitive Pareto decisions with incomplete accuracy
    if result[ACCURACY].isna().any():

        result["pareto_optimal"] = pd.array(
            [pd.NA] * len(result),
            dtype="boolean",
        )

        result["dominated_by_count"] = pd.array(
            [pd.NA] * len(result),
            dtype="Int64",
        )

        result["dominated_by"] = pd.NA
        result["pareto_status"] = "pending_accuracy"

        print(
            f"[PENDING] {dataset}: "
            "incomplete accuracy results"
        )

        return result

    records = result.to_dict("records")

    optimal = []
    counts = []
    dominators = []

    # Compare each model with every model in the same dataset
    for target in records:

        dominating_models = [
            f"{candidate['model']}-{candidate['precision']}"
            for candidate in records
            if dominates(candidate, target)
        ]

        optimal.append(
            len(dominating_models) == 0
        )

        counts.append(
            len(dominating_models)
        )

        dominators.append(
            "; ".join(dominating_models)
        )

    # Add Pareto analysis results
    result["pareto_optimal"] = pd.array(
        optimal,
        dtype="boolean",
    )

    result["dominated_by_count"] = pd.array(
        counts,
        dtype="Int64",
    )

    result["dominated_by"] = dominators

    result["pareto_status"] = [
        "optimal" if value else "dominated"
        for value in optimal
    ]

    print(
        f"[OK] {dataset}: "
        f"{sum(optimal)} Pareto-optimal configurations"
    )

    return result


def main():
    """Perform Pareto analysis for all datasets."""

    print("Performing Pareto analysis...\n")

    # 1. Load and validate experimental results
    df = validate(
        pd.read_csv(INPUT_PATH)
    )

    # 2. Perform Pareto analysis for each dataset
    results = pd.concat(
        [
            analyze_dataset(df, dataset)
            for dataset in DATASETS
        ],
        ignore_index=True,
    )

    # 3. Save analysis results
    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # 4. Extract Pareto-optimal configurations
    optimal = results[
        results["pareto_status"] == "optimal"
    ]

    display_columns = (
        KEYS + [ACCURACY] + COST_METRICS
    )

    # 5. Display analysis results
    print(
        "\n=== Pareto-optimal configurations ===\n"
    )

    print(
        optimal[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\n[OK] Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
