"""Summarize path-patching effects and matched controls."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=directory / "results/path_results.json"
    )
    parser.add_argument(
        "--output", type=Path, default=directory / "results/path_analysis.json"
    )
    parser.add_argument(
        "--examples", type=Path, default=directory / "data/factorial_examples.jsonl"
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=29)
    return parser.parse_args()


def bidirectional(scores: dict[str, Any], prefix: str) -> np.ndarray | None:
    restore = scores.get(f"{prefix}_restore")
    corrupt = scores.get(f"{prefix}_corrupt")
    if restore is None or corrupt is None:
        return None
    return (
        np.asarray(restore["values"], dtype=np.float64)
        + np.asarray(corrupt["values"], dtype=np.float64)
    ) / 2


def interval(
    values: np.ndarray, rng: np.random.Generator, samples: int
) -> list[float]:
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(
    values: np.ndarray, rng: np.random.Generator, samples: int
) -> dict[str, Any]:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "positive_fraction": float((values > 0).mean()),
        "mean_95_ci": interval(values, rng, samples),
    }


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    with args.examples.open(encoding="utf-8") as handle:
        examples = {row["example_id"]: row for line in handle if (row := json.loads(line))}
    rng = np.random.default_rng(args.seed)
    rows = []
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in payload["results"]:
        scores = result["scores"]
        path_values = bidirectional(scores, "path")
        assert path_values is not None
        control_arrays = {
            control: values
            for control in ("wrong_position", "shuffled", "random_path")
            if (values := bidirectional(scores, control)) is not None
        }
        path_summary = summarize(path_values, rng, args.bootstrap_samples)
        control_summaries = {
            name: summarize(values, rng, args.bootstrap_samples)
            for name, values in control_arrays.items()
        }
        control_ceiling = max(
            (abs(summary["mean"]) for summary in control_summaries.values()),
            default=0.0,
        )
        example_relations = np.asarray(
            [examples[example_id]["clean"]["relation"] for example_id in result["example_ids"]]
        )
        relation_breakdown = {}
        for relation in ("capital", "currency", "language"):
            mask = example_relations == relation
            if not mask.any():
                continue
            relation_controls = {
                name: float(np.mean(values[mask]))
                for name, values in control_arrays.items()
            }
            relation_breakdown[relation] = {
                "n": int(mask.sum()),
                "path_mean": float(path_values[mask].mean()),
                "path_median": float(np.median(path_values[mask])),
                "path_mean_95_ci": interval(
                    path_values[mask], rng, args.bootstrap_samples
                ),
                "control_means": relation_controls,
                "margin_over_abs_control_ceiling": float(
                    path_values[mask].mean()
                    - max(
                        (abs(value) for value in relation_controls.values()),
                        default=0.0,
                    )
                ),
            }
        row = {
            "path": result["spec"]["name"],
            "family": result["spec"]["family"],
            "template": result["template"],
            "intervention": result["spec"]["intervention"],
            "num_examples": result["num_examples"],
            "bidirectional_path": path_summary,
            "controls": control_summaries,
            "control_ceiling_abs_mean": control_ceiling,
            "mean_margin_over_control_ceiling": path_summary["mean"] - control_ceiling,
            "by_relation": relation_breakdown,
            "source_node": summarize(
                bidirectional(scores, "source_node"), rng, args.bootstrap_samples
            ),
            "receiver_node": summarize(
                bidirectional(scores, "receiver_node"), rng, args.bootstrap_samples
            ),
        }
        rows.append(row)
        by_path[row["path"]].append(row)

    replication = []
    for path, template_rows in by_path.items():
        template_means = {
            row["template"]: row["bidirectional_path"]["mean"]
            for row in template_rows
        }
        template_margins = {
            row["template"]: row["mean_margin_over_control_ceiling"]
            for row in template_rows
        }
        replication.append(
            {
                "path": path,
                "family": template_rows[0]["family"],
                "template_means": template_means,
                "template_margins_over_controls": template_margins,
                "mean_across_templates": float(np.mean(list(template_means.values()))),
                "minimum_template_mean": float(min(template_means.values())),
                "positive_in_both_templates": all(
                    value > 0 for value in template_means.values()
                ),
                "beats_controls_in_both_templates": all(
                    value > 0 for value in template_margins.values()
                ),
            }
        )
    replication.sort(key=lambda row: row["mean_across_templates"], reverse=True)

    families: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row["bidirectional_path"]["mean"])
    family_summary = [
        {
            "family": family,
            "mean_path_recovery": float(np.mean(values)),
            "median_path_recovery": float(np.median(values)),
            "num_path_template_tests": len(values),
        }
        for family, values in families.items()
    ]
    family_summary.sort(key=lambda row: row["mean_path_recovery"], reverse=True)

    analysis = {
        "method": {
            "primary_effect": "mean of clean-restoration and clean-corruption normalized recovery",
            "uncertainty": (
                f"{args.bootstrap_samples}-sample within-path example bootstrap"
            ),
            "control_ceiling": (
                "largest absolute mean among wrong-position, shuffled-donor, "
                "and random-receiver path controls"
            ),
        },
        "path_template_results": rows,
        "cross_template_replication": replication,
        "family_summary": family_summary,
    }
    args.output.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print("Top replicated paths")
    for row in replication[:10]:
        print(
            f"{row['mean_across_templates']:+.4f} "
            f"min={row['minimum_template_mean']:+.4f} "
            f"controls={row['beats_controls_in_both_templates']} {row['path']}"
        )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
