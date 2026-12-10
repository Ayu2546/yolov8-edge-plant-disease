"""Generate thesis figures from the aggregated experimental results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Allow execution without a graphical display.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT_DIR / "results" / "analysis"
FIGURES_DIR = ANALYSIS_DIR / "figures"

MODELS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]
MODEL_LABELS = ["YOLOv8" + model[-1] for model in MODELS]
PRECISIONS = ["FP32", "INT8"]
KEYS = ["model", "precision"]
X = np.arange(len(MODELS))

SUMMARY_COLUMNS = [
    "accuracy",
    "size_mb",
    "latency_mean_ms",
    "latency_std_ms",
    "peak_rss_mean_mib",
    "peak_rss_std_mib",
]
EFFECT_COLUMNS = [
    "size_reduction_pct",
    "latency_reduction_pct",
    "memory_reduction_pct",
    "speedup",
]


def load_results():
    """Load and validate both input CSV files."""
    summary = pd.read_csv(ANALYSIS_DIR / "summary.csv")
    effects = pd.read_csv(ANALYSIS_DIR / "quantization_effects.csv")

    expected = pd.MultiIndex.from_product([MODELS, PRECISIONS], names=KEYS)
    summary = summary.set_index(KEYS, verify_integrity=True)
    effects = effects.set_index("model", verify_integrity=True)

    if set(summary.index) != set(expected):
        raise ValueError("Unexpected model/precision combinations in summary.csv")
    if set(effects.index) != set(MODELS):
        raise ValueError("Unexpected models in quantization_effects.csv")

    summary = summary.reindex(expected)
    effects = effects.reindex(MODELS)

    for name, frame, columns in [
        ("summary.csv", summary, SUMMARY_COLUMNS),
        ("quantization_effects.csv", effects, EFFECT_COLUMNS),
    ]:
        if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: missing or non-finite measurements")

    if not summary["accuracy"].between(0, 1).all():
        raise ValueError("Accuracy must be between 0 and 1")
    if not summary[["size_mb", "latency_mean_ms", "peak_rss_mean_mib"]].gt(0).all().all():
        raise ValueError("Resource measurements must be positive")
    if not summary[["latency_std_ms", "peak_rss_std_mib"]].ge(0).all().all():
        raise ValueError("Standard deviations must be non-negative")

    # Verify that effects correspond to the current summary.csv.
    fp32 = summary.xs("FP32", level="precision")
    int8 = summary.xs("INT8", level="precision")
    for metric, column in [
        ("size_mb", "size_reduction_pct"),
        ("latency_mean_ms", "latency_reduction_pct"),
        ("peak_rss_mean_mib", "memory_reduction_pct"),
    ]:
        expected_effect = (1 - int8[metric] / fp32[metric]) * 100
        if not np.allclose(effects[column], expected_effect, atol=1e-6, rtol=1e-6):
            raise ValueError(f"Inconsistent quantization effect: {column}")
    if not np.allclose(effects["speedup"], fp32["latency_mean_ms"] / int8["latency_mean_ms"], atol=1e-6, rtol=1e-6):
        raise ValueError("Inconsistent inference speedup")

    return summary, effects


def create_figure(title, ylabel):
    """Create a figure with a consistent layout and English labels."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    ax.set_title(title, pad=12)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.set_xticks(X, MODEL_LABELS)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save_figure(fig, filename):
    """Save a high-resolution PNG and a vector PDF."""
    try:
        for extension in ["png", "pdf"]:
            output_path = FIGURES_DIR / f"{filename}.{extension}"
            fig.savefig(output_path, dpi=300)
            print(f"[OK] Saved: {output_path}")
    finally:
        plt.close(fig)


def plot_comparison(summary, metric, title, ylabel, filename, error_metric=None, scale=1):
    """Plot FP32 and INT8 side by side, optionally with session-level SD."""
    fig, ax = create_figure(title, ylabel)
    width = 0.36
    upper = 0.0

    for i, precision in enumerate(PRECISIONS):
        data = summary.xs(precision, level="precision").reindex(MODELS)
        values = data[metric].to_numpy() * scale
        errors = data[error_metric].to_numpy() * scale if error_metric else None
        positions = X + (i - 0.5) * width
        bars = ax.bar(
            positions, values, width,
            label=precision, yerr=errors,
            capsize=3 if errors is not None else 0,
            edgecolor="black", linewidth=0.6,
            hatch="///" if precision == "INT8" else None,
            error_kw={"elinewidth": 0.9, "capthick": 0.9},
        )
        labels = [f"{v:.1f}".removesuffix(".0") + "%" if metric == "accuracy" else f"{v:.2f}" for v in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        upper = max(upper, float(np.max(values + (errors if errors is not None else 0))))

    if metric == "accuracy":
        ax.set_ylim(0, 108)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_title(title, pad=35)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    else:
        ax.set_ylim(0, max(upper * 1.23, 1))
        ax.legend(loc="upper center", ncol=2, frameon=False)
    if error_metric:
        ax.set_xlabel("Model (error bars: SD across 5 sessions)")
    save_figure(fig, filename)


def plot_reduction_rates(effects):
    """Compare reductions relative to FP32 for all model sizes."""
    fig, ax = create_figure("Resource reduction by INT8 quantization", "Reduction (%)")
    for metric, label, marker, style in [
        ("size_reduction_pct", "Model size", "o", "-"),
        ("latency_reduction_pct", "Inference latency", "s", "--"),
        ("memory_reduction_pct", "Peak RSS", "^", "-."),
    ]:
        ax.plot(X, effects[metric], label=label, marker=marker, linestyle=style, linewidth=1.8)
    minimum = float(effects[EFFECT_COLUMNS[:3]].min().min())
    ax.set_ylim(min(0, minimum * 1.15), 100)
    if minimum < 0:
        ax.axhline(0, color="0.4", linewidth=0.8)
    ax.legend(loc="best", frameon=False)
    save_figure(fig, "quantization_reduction_rates")


def plot_speedup(effects):
    """Plot FP32 latency divided by INT8 latency."""
    fig, ax = create_figure("Inference speedup by INT8 quantization", "Speedup (FP32 / INT8)")
    bars = ax.bar(X, effects["speedup"], width=0.55, edgecolor="black", linewidth=0.6)
    ax.bar_label(bars, fmt="%.2fx", padding=4, fontsize=9)
    ax.axhline(1, color="0.35", linestyle="--", linewidth=1, label="No speedup (1x)")
    ax.set_ylim(0, max(1.35, float(effects["speedup"].max()) * 1.22))
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, "quantization_speedup")


def main():
    print("Generating experimental result figures...\n")
    summary, effects = load_results()
    print("[OK] Input CSV files validated")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})

    plot_comparison(summary, "accuracy", "Classification accuracy", "Accuracy (%)", "accuracy_comparison", scale=100)
    plot_comparison(summary, "size_mb", "Model file size", "Model size (MB)", "model_size_comparison")
    plot_comparison(summary, "latency_mean_ms", "Mean inference latency", "Latency (ms)", "latency_comparison", error_metric="latency_std_ms")
    plot_comparison(summary, "peak_rss_mean_mib", "Mean peak memory usage", "Peak RSS (MiB)", "memory_comparison", error_metric="peak_rss_std_mib")
    plot_reduction_rates(effects)
    plot_speedup(effects)
    print("\n[OK] All 6 figures generated in PNG and PDF formats")


if __name__ == "__main__":
    main()
