"""Generate summary figures for the Qwen3-4B retrieval-head experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "Country → capital": ROOT / "country_capitals" / "full_results",
    "Element → symbol": ROOT / "element_symbols" / "full_results",
}
OUTPUT_DIR = ROOT / "head_retrieval_figures"

BLUE = "#2563A6"
ORANGE = "#D97706"
TEAL = "#2A7F73"
GRAY = "#64748B"
LIGHT_GRAY = "#CBD5E1"
SHARED = "#7C3AED"


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
        }
    )


def save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_validation_summary(data: dict[str, dict]) -> None:
    modes = ["all", "subject", "output"]
    labels = ["All positions", "Subject position", "Output position"]
    x = np.arange(len(modes))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (relation, payload) in zip(axes, data.items()):
        validation = payload["summary"]["validation"]
        relp = [validation[mode]["head"]["relp_exact_pearson"] for mode in modes]
        attr = [
            validation[mode]["head"]["attribution_exact_pearson"] for mode in modes
        ]
        ax.bar(x - width / 2, relp, width, color=BLUE, label="RelP")
        ax.bar(x + width / 2, attr, width, color=ORANGE, label="Attribution")
        ax.set_title(relation)
        ax.set_xticks(x, labels, rotation=18, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Patched token positions")
        for xpos, values in ((x - width / 2, relp), (x + width / 2, attr)):
            for xx, value in zip(xpos, values):
                ax.text(xx, value + 0.025, f"{value:.2f}", ha="center", fontsize=8)
        n = payload["summary"]["num_pairs"]
        ax.text(
            0.02,
            0.03,
            f"{n} matched pairs · 5-fold candidate selection",
            transform=ax.transAxes,
            color=GRAY,
            fontsize=8,
        )

    axes[0].set_ylabel("Pearson r with exact activation patching")
    axes[1].legend(loc="lower right")
    fig.suptitle(
        "RelP validation on cross-validated candidate attention heads",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.04,
        "Higher is better. Candidate heads were selected using training-fold RelP only.",
        ha="center",
        color=GRAY,
        fontsize=8,
    )
    fig.tight_layout()
    save(fig, "01_validation_summary.png")


def plot_output_scatter(data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.1))
    methods = [
        ("relp_score", "RelP", BLUE),
        ("attribution_score", "Attribution", ORANGE),
    ]

    for row_index, (relation, payload) in enumerate(data.items()):
        rows = [
            row
            for row in payload["rows"]
            if row["mode"] == "output" and row["kind"] == "head"
        ]
        exact = np.array([row["exact_patch_score"] for row in rows])
        all_predictions = np.concatenate(
            [np.array([row[key] for row in rows]) for key, _, _ in methods]
        )
        lo = min(exact.min(), all_predictions.min())
        hi = max(exact.max(), all_predictions.max())
        margin = max((hi - lo) * 0.06, 0.01)

        for col_index, (key, method, color) in enumerate(methods):
            ax = axes[row_index, col_index]
            prediction = np.array([row[key] for row in rows])
            ax.scatter(
                prediction,
                exact,
                s=20,
                alpha=0.55,
                color=color,
                edgecolors="white",
                linewidths=0.3,
            )
            ax.plot(
                [lo - margin, hi + margin],
                [lo - margin, hi + margin],
                linestyle="--",
                color=GRAY,
                linewidth=1,
            )
            summary = payload["summary"]["validation"]["output"]["head"]
            correlation = summary[f"{key.removesuffix('_score')}_exact_pearson"]
            ax.set_title(f"{relation}: {method} (r = {correlation:.2f})")
            ax.set_xlim(lo - margin, hi + margin)
            ax.set_ylim(lo - margin, hi + margin)
            ax.set_xlabel(f"{method} normalized recovery")
            ax.set_ylabel("Exact-patch normalized recovery")

    fig.suptitle(
        "Output-position scores predict exact causal recovery",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.015,
        "Each point is one held-out pair × candidate head; dashed line is y = x.",
        ha="center",
        color=GRAY,
        fontsize=8,
    )
    fig.tight_layout()
    save(fig, "02_output_head_scatter.png")


def plot_top_heads(data: dict[str, dict]) -> None:
    shared_heads = {"L35H25", "L26H20"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))

    for ax, (relation, payload) in zip(axes, data.items()):
        candidates = [
            row
            for row in payload["analysis"]["component_validation"]["output"]
            if row["kind"] == "head"
        ]
        candidates.sort(key=lambda row: row["mean_absolute_exact_patch_score"])
        names = [row["candidate"] for row in candidates]
        exact = [row["mean_absolute_exact_patch_score"] for row in candidates]
        relp = [abs(row["mean_relp_score"]) for row in candidates]
        y = np.arange(len(candidates))
        colors = [SHARED if name in shared_heads else TEAL for name in names]

        ax.barh(y, exact, height=0.66, color=colors, alpha=0.9)
        ax.scatter(relp, y, marker="D", s=28, color="white", edgecolor=BLUE, zorder=3)
        ax.set_yticks(y, names)
        ax.set_xlabel("Mean absolute normalized recovery")
        ax.set_title(relation)
        for yy, row in zip(y, candidates):
            ax.text(
                row["mean_absolute_exact_patch_score"] + 0.008,
                yy,
                f'n={row["n"]}',
                va="center",
                fontsize=7,
                color=GRAY,
            )

    axes[0].set_ylabel("Output-position candidate head")
    axes[1].legend(
        handles=[
            Line2D(
                [],
                [],
                marker="D",
                markerfacecolor="white",
                markeredgecolor=BLUE,
                linestyle="none",
                label="|Mean RelP|",
            ),
            Patch(facecolor=TEAL, label="|Mean exact patch|"),
            Patch(facecolor=SHARED, label="Selected in both relations"),
        ],
        loc="lower right",
        fontsize=8,
    )
    fig.suptitle(
        "Causal effect of retrieved output-position heads",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Bars show held-out exact activation-patching recovery; diamonds show RelP estimates.",
        ha="center",
        color=GRAY,
        fontsize=8,
    )
    fig.tight_layout()
    save(fig, "03_top_retrieval_heads.png")


def plot_cross_relation_transfer() -> None:
    tests = [
        (
            "Element heads → capitals",
            load_json(EXPERIMENTS["Country → capital"] / "element_head_test.json"),
        ),
        (
            "Capital heads → elements",
            load_json(EXPERIMENTS["Element → symbol"] / "country_head_test.json"),
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)

    for ax, (title, payload) in zip(axes, tests):
        rows = sorted(
            payload["results"],
            key=lambda row: row["mean_output_position_recovery"],
            reverse=True,
        )
        names = [row["candidate"] for row in rows]
        recovery = [100 * row["mean_output_position_recovery"] for row in rows]
        positive = [100 * row["positive_output_recovery_fraction"] for row in rows]
        x = np.arange(len(rows))
        width = 0.36
        ax.bar(x - width / 2, recovery, width, color=BLUE, label="Mean recovery")
        ax.bar(x + width / 2, positive, width, color=LIGHT_GRAY, label="Positive pairs")
        ax.set_title(title)
        ax.set_xticks(x, names)
        ax.set_xlabel("Transferred candidate head")
        for xx, row in zip(x, rows):
            ax.text(
                xx - width / 2,
                recovery[names.index(row["candidate"])] + 2,
                f'{row["mean_output_position_recovery"]:.1%}',
                ha="center",
                fontsize=8,
                color=BLUE,
            )
            ax.text(
                xx,
                -13,
                f'rank {row["relp_rank_of_1152_heads"]}',
                ha="center",
                fontsize=7,
                color=GRAY,
            )
        ax.set_ylim(-16, 108)

    axes[0].set_ylabel("Pairs / recovery (%)")
    axes[1].legend(loc="upper right")
    fig.suptitle(
        "Retrieval heads partially transfer across factual relations",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Recovery is exact output-position activation patching; ranks use target-relation RelP among 1,152 heads.",
        ha="center",
        color=GRAY,
        fontsize=8,
    )
    fig.tight_layout()
    save(fig, "04_cross_relation_transfer.png")


def main() -> None:
    setup_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    for relation, result_dir in EXPERIMENTS.items():
        data[relation] = {
            "summary": load_json(result_dir / "summary.json"),
            "analysis": load_json(result_dir / "analysis.json"),
            "rows": load_jsonl(result_dir / "validation_rows.jsonl"),
        }

    plot_validation_summary(data)
    plot_output_scatter(data)
    plot_top_heads(data)
    plot_cross_relation_transfer()
    print(f"Wrote 4 figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
