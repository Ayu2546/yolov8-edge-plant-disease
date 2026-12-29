"""Generate thesis figures from the aggregated experimental results."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd


# Directory paths
ROOT_DIR = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT_DIR / "results" / "analysis"
FIGURES_DIR = ANALYSIS_DIR / "figures"

# Experimental configurations
DATASETS = ["strawberry", "tomato"]
MODELS = [f"yolov8{size}" for size in "nsmlx"]
MODEL_LABELS = [f"YOLOv8{model[-1]}" for model in MODELS]
PRECISIONS = ["FP32", "INT8"]
KEYS = ["dataset", "model", "precision"]
X = np.arange(len(MODELS))

# Plot styles
COLORS = {
    "FP32": "#4C78A8",
    "INT8": "#F58518",
}

MARKERS = {
    "FP32": "o",
    "INT8": "s",
}

RESOURCE_COLUMNS = [
    "size_mb",
    "latency_mean_ms",
    "latency_std_ms",
    "peak_rss_mean_mib",
    "peak_rss_std_mib",
]

REDUCTION_METRICS = [
    ("size_mb", "size_reduction_pct", "Model size", "o"),
    (
        "latency_mean_ms",
        "latency_reduction_pct",
        "Inference latency",
        "s",
    ),
    (
        "peak_rss_mean_mib",
        "memory_reduction_pct",
        "Peak RSS",
        "^",
    ),
]


def load_results():
    """Load and validate the three experimental result files."""

    expected = pd.MultiIndex.from_product(
        [DATASETS, MODELS, PRECISIONS],
        names=KEYS,
    )

    expected_effects = pd.MultiIndex.from_product(
        [DATASETS, MODELS],
        names=KEYS[:2],
    )

    summary = pd.read_csv(
        ANALYSIS_DIR / "summary.csv"
    ).set_index(KEYS, verify_integrity=True)

    effects = pd.read_csv(
        ANALYSIS_DIR / "quantization_effects.csv"
    ).set_index(KEYS[:2], verify_integrity=True)

    pareto = pd.read_csv(
        ANALYSIS_DIR / "pareto_results.csv"
    ).set_index(KEYS, verify_integrity=True)

    for name, frame, index in [
        ("summary", summary, expected),
        ("effects", effects, expected_effects),
        ("pareto", pareto, expected),
    ]:
        if set(frame.index) != set(index):
            raise ValueError(
                f"{name}: unexpected configurations"
            )

    summary = summary.reindex(expected)
    effects = effects.reindex(expected_effects)
    pareto = pareto.reindex(expected)

    # Validate resource measurements
    if not np.isfinite(
        summary[RESOURCE_COLUMNS]
    ).all().all():
        raise ValueError(
            "Missing or invalid resource measurements"
        )

    if not summary[
        ["size_mb", "latency_mean_ms", "peak_rss_mean_mib"]
    ].gt(0).all().all():
        raise ValueError(
            "Resource measurements must be positive"
        )

    if not summary[
        ["latency_std_ms", "peak_rss_std_mib"]
    ].ge(0).all().all():
        raise ValueError(
            "Standard deviations must be non-negative"
        )

    if not summary["accuracy"].dropna().between(0, 1).all():
        raise ValueError(
            "Invalid classification accuracy"
        )

    # Verify quantization effects against the summary
    fp32 = summary.xs("FP32", level="precision")
    int8 = summary.xs("INT8", level="precision")

    for metric, column, _, _ in REDUCTION_METRICS:
        expected_effect = (
            1 - int8[metric] / fp32[metric]
        ) * 100

        if not np.allclose(
            effects[column], expected_effect
        ):
            raise ValueError(
                f"Inconsistent effect: {column}"
            )

    if not np.allclose(
        effects["speedup"],
        fp32["latency_mean_ms"] / int8["latency_mean_ms"],
    ):
        raise ValueError(
            "Inconsistent inference speedup"
        )

    if not np.allclose(
        effects["accuracy_change_pp"],
        100 * (int8["accuracy"] - fp32["accuracy"]),
        equal_nan=True,
    ):
        raise ValueError(
            "Inconsistent accuracy change"
        )

    # Prevent plotting outdated Pareto results
    for col in ["accuracy"] + RESOURCE_COLUMNS:
        if not np.allclose(
            pareto[col],
            summary[col],
            equal_nan=True,
        ):
            raise ValueError(
                f"Outdated Pareto results: {col}"
            )

    for dataset in DATASETS:
        scores = summary.xs(
            dataset, level="dataset"
        )["accuracy"]

        statuses = pareto.xs(
            dataset, level="dataset"
        )["pareto_status"]

        if scores.isna().any():
            if not statuses.eq("pending_accuracy").all():
                raise ValueError(
                    f"{dataset}: invalid pending status"
                )
        else:
            if not statuses.isin(
                ["optimal", "dominated"]
            ).all():
                raise ValueError(
                    f"{dataset}: invalid Pareto status"
                )

            if not statuses.eq("optimal").any():
                raise ValueError(
                    f"{dataset}: no Pareto-optimal models"
                )

    print(
        "[OK] Summary, quantization effects, "
        "and Pareto results validated"
    )

    return summary, effects, pareto


def create_figure(title, ylabel):
    """Create a consistent figure layout."""

    fig, ax = plt.subplots(
        figsize=(7.2, 4.5),
        layout="constrained",
    )

    ax.set_title(title, pad=12)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.set_xticks(X, MODEL_LABELS)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    return fig, ax


def save_figure(fig, dataset, filename):
    """Save high-resolution PNG and vector PDF files."""

    directory = FIGURES_DIR / dataset

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        for extension in ["png", "pdf"]:
            path = directory / f"{filename}.{extension}"

            fig.savefig(path, dpi=300)

            print(f"[OK] Saved: {path}")

    finally:
        plt.close(fig)


def plot_comparison(
    summary,
    dataset,
    metric,
    title,
    ylabel,
    filename,
    error_metric=None,
):
    """Compare FP32 and INT8 resource measurements."""

    fig, ax = create_figure(
        f"{dataset.title()}: {title}",
        ylabel,
    )

    width = 0.36
    upper = 0.0

    for i, precision in enumerate(PRECISIONS):
        data = summary.xs(
            precision,
            level="precision",
        ).reindex(MODELS)

        values = data[metric].to_numpy()

        errors = (
            data[error_metric].to_numpy()
            if error_metric else None
        )

        bars = ax.bar(
            X + (i - 0.5) * width,
            values,
            width,
            label=precision,
            color=COLORS[precision],
            yerr=errors,
            capsize=3 if errors is not None else 0,
            edgecolor="black",
            linewidth=0.6,
            hatch="///" if precision == "INT8" else None,
            error_kw={
                "elinewidth": 0.9,
                "capthick": 0.9,
            },
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=8,
        )

        upper = max(
            upper,
            float(
                np.max(
                    values
                    + (errors if errors is not None else 0)
                )
            ),
        )

    ax.set_ylim(0, max(1, upper * 1.24))

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    if error_metric:
        ax.set_xlabel(
            "Model (error bars: SD across 5 sessions)"
        )

    save_figure(fig, dataset, filename)


def accuracy_limits(values):
    """Choose a readable axis range for accuracy point plots."""

    minimum = float(np.min(values))
    padding = max(0.25, (100 - minimum) * 0.15)

    return max(0, minimum - padding), 100 + padding


def set_accuracy_axis(ax, values):
    """Keep accuracy ticks within the possible range."""

    lower, upper = accuracy_limits(values)

    ax.set_ylim(lower, upper)

    ticks = [
        tick for tick in ax.get_yticks()
        if lower <= tick < 100 - 1e-8
    ]

    ax.set_yticks(ticks + [100.0])


def plot_accuracy(summary, dataset):
    """Show accuracy differences without truncated bars."""

    fig, ax = create_figure(
        f"{dataset.title()}: Classification accuracy",
        "Accuracy (%)",
    )

    for i, precision in enumerate(PRECISIONS):
        data = summary.xs(
            precision,
            level="precision",
        ).reindex(MODELS)

        values = data["accuracy"].to_numpy() * 100
        positions = X + (i - 0.5) * 0.42

        ax.scatter(
            positions,
            values,
            label=precision,
            color=COLORS[precision],
            marker=MARKERS[precision],
            s=50,
            zorder=3,
        )

        for x, value in zip(positions, values):
            ax.annotate(
                f"{value:.2f}",
                (x, value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_xlim(-0.5, len(MODELS) - 0.5)

    set_accuracy_axis(
        ax,
        summary["accuracy"].to_numpy() * 100,
    )

    ax.legend(
        loc="lower right",
        ncol=2,
        frameon=False,
    )

    save_figure(
        fig, dataset, "accuracy_comparison"
    )


def plot_reduction_rates(effects, dataset):
    """Compare reductions relative to FP32."""

    fig, ax = create_figure(
        f"{dataset.title()}: INT8 resource reduction",
        "Reduction (%)",
    )

    for _, column, label, marker in REDUCTION_METRICS:
        ax.plot(
            X,
            effects[column],
            marker=marker,
            label=label,
            linewidth=1.8,
        )

    minimum = float(
        effects[
            [item[1] for item in REDUCTION_METRICS]
        ].min().min()
    )

    ax.set_ylim(min(0, minimum - 3), 100)

    ax.axhline(
        0,
        color="0.4",
        linewidth=0.8,
    )

    ax.legend(
        loc="upper left",
        frameon=False,
    )

    save_figure(
        fig, dataset, "quantization_reduction_rates"
    )


def plot_speedup(effects, dataset):
    """Plot FP32 latency divided by INT8 latency."""

    fig, ax = create_figure(
        f"{dataset.title()}: INT8 inference speedup",
        "Speedup (FP32 / INT8)",
    )

    bars = ax.bar(
        X,
        effects["speedup"],
        width=0.55,
        color=COLORS["INT8"],
        edgecolor="black",
        linewidth=0.6,
    )

    ax.bar_label(
        bars,
        fmt="%.2fx",
        padding=4,
        fontsize=9,
    )

    ax.axhline(
        1,
        color="0.35",
        linestyle="--",
        label="No speedup (1x)",
    )

    ax.set_ylim(
        0,
        max(
            1.35,
            float(effects["speedup"].max()) * 1.22,
        ),
    )

    ax.legend(
        loc="upper left",
        frameon=False,
    )

    save_figure(
        fig, dataset, "quantization_speedup"
    )


def plot_pareto(pareto, dataset):
    """Show 2D projections of the four-objective Pareto results."""

    data = pareto.reset_index()

    optimal = data[
        data["pareto_status"] == "optimal"
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4.8),
        sharey=True,
    )

    metrics = [
        (
            "latency_mean_ms",
            "Latency (ms, log scale)",
        ),
        (
            "peak_rss_mean_mib",
            "Peak RSS (MiB, log scale)",
        ),
        (
            "size_mb",
            "Model size (MB, log scale)",
        ),
    ]

    model_colors = dict(
        zip(MODELS, plt.get_cmap("tab10").colors)
    )

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MARKERS[p],
            color="0.65",
            label=f"Dominated {p}",
        )
        for p in PRECISIONS
    ]

    for row in optimal.itertuples(index=False):
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=MARKERS[row.precision],
                markerfacecolor=model_colors[row.model],
                markeredgecolor="black",
                color=model_colors[row.model],
                label=f"YOLOv8{row.model[-1]} {row.precision}",
            )
        )

    for ax, (metric, xlabel) in zip(axes, metrics):
        for row in data.itertuples(index=False):

            is_optimal = row.pareto_status == "optimal"

            ax.scatter(
                getattr(row, metric),
                row.accuracy * 100,
                marker=MARKERS[row.precision],
                c=[
                    model_colors[row.model]
                    if is_optimal else "0.65"
                ],
                edgecolors=(
                    "black" if is_optimal else "none"
                ),
                s=34 if is_optimal else 18,
                zorder=3 if is_optimal else 2,
            )

        ax.set_xscale("log")

        ax.xaxis.set_major_locator(
            LogLocator(base=10, subs=(1, 2, 5))
        )

        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda value, _: f"{value:g}"
            )
        )

        ax.xaxis.set_minor_formatter(
            plt.NullFormatter()
        )

        ax.set_xlabel(xlabel)

        set_accuracy_axis(
            ax,
            data["accuracy"].to_numpy() * 100,
        )

        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)

        ax.spines[
            ["top", "right"]
        ].set_visible(False)

    axes[0].set_ylabel("Accuracy (%)")

    fig.suptitle(
        f"{dataset.title()}: Four-objective Pareto analysis"
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=min(5, len(handles)),
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        top=0.86,
        bottom=0.21 + 0.05 * ((len(handles) - 1) // 5),
        wspace=0.16,
    )

    save_figure(fig, dataset, "pareto_analysis")


def main():
    print("Generating experimental result figures...\n")

    summary, effects, pareto = load_results()

    plt.rcParams.update({
        "font.size": 11,
        "pdf.fonttype": 42,
    })

    count = 0

    for dataset in DATASETS:

        s = summary.xs(
            dataset, level="dataset"
        )

        e = effects.xs(
            dataset, level="dataset"
        )

        p = pareto.xs(
            dataset, level="dataset"
        )

        # 1. Model size
        plot_comparison(
            s, dataset,
            "size_mb",
            "Model file size",
            "Model size (MB)",
            "model_size_comparison",
        )

        # 2. Inference latency
        plot_comparison(
            s, dataset,
            "latency_mean_ms",
            "Mean inference latency",
            "Latency (ms)",
            "latency_comparison",
            "latency_std_ms",
        )

        # 3. Memory usage
        plot_comparison(
            s, dataset,
            "peak_rss_mean_mib",
            "Mean peak memory usage",
            "Peak RSS (MiB)",
            "memory_comparison",
            "peak_rss_std_mib",
        )

        # 4. Quantization effects
        plot_reduction_rates(e, dataset)

        # 5. Inference speedup
        plot_speedup(e, dataset)

        count += 5

        # 6. Accuracy and Pareto analysis
        if s["accuracy"].isna().any():
            print(
                f"[PENDING] {dataset}: "
                "skipping accuracy and Pareto figures"
            )
        else:
            plot_accuracy(s, dataset)
            plot_pareto(p, dataset)

            count += 2

    print(
        f"\n[OK] {count} figures generated "
        "in PNG and PDF formats"
    )


if __name__ == "__main__":
    main()
