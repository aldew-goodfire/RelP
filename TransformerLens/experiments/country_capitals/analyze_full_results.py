"""Add clustered-bootstrap uncertainty and candidate summaries to full results."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch


MODES = ("all", "subject", "output")


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir", type=Path, default=directory / "full_results"
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def pearson(rows: list[dict[str, Any]], field: str) -> float:
    predicted = torch.tensor([row[field] for row in rows])
    exact = torch.tensor([row["exact_patch_score"] for row in rows])
    if predicted.std() == 0 or exact.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([predicted, exact]))[0, 1])


def bootstrap_difference(
    rows: list[dict[str, Any]], samples: int, seed: int
) -> dict[str, float]:
    by_pair: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pair[row["pair_id"]].append(row)
    pair_ids = sorted(by_pair)
    rng = random.Random(seed)
    differences = []
    for _ in range(samples):
        sampled_rows = []
        for pair_id in rng.choices(pair_ids, k=len(pair_ids)):
            sampled_rows.extend(by_pair[pair_id])
        relp = pearson(sampled_rows, "relp_score")
        attribution = pearson(sampled_rows, "attribution_score")
        if not torch.isnan(torch.tensor(relp - attribution)):
            differences.append(relp - attribution)
    tensor = torch.tensor(differences)
    return {
        "observed_difference": pearson(rows, "relp_score")
        - pearson(rows, "attribution_score"),
        "cluster_bootstrap_ci_low": float(torch.quantile(tensor, 0.025)),
        "cluster_bootstrap_ci_high": float(torch.quantile(tensor, 0.975)),
        "bootstrap_probability_relp_better": float((tensor > 0).float().mean()),
    }


def candidate_name(candidate: dict[str, Any]) -> str:
    if candidate["kind"] == "head":
        return f"L{candidate['layer']}H{candidate['head']}"
    return f"MLP{candidate['layer']}"


def main() -> None:
    args = parse_args()
    with (args.results_dir / "validation_rows.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    selected = json.loads(
        (args.results_dir / "selected_candidates.json").read_text(encoding="utf-8")
    )

    uncertainty: dict[str, Any] = {}
    for mode_index, mode in enumerate(MODES):
        uncertainty[mode] = {}
        mode_rows = [row for row in rows if row["mode"] == mode]
        for kind_index, kind in enumerate(("all", "head", "mlp")):
            selected_rows = (
                mode_rows
                if kind == "all"
                else [row for row in mode_rows if row["kind"] == kind]
            )
            uncertainty[mode][kind] = bootstrap_difference(
                selected_rows,
                args.bootstrap_samples,
                args.seed + mode_index * 10 + kind_index,
            )

    frequencies: dict[str, list[dict[str, Any]]] = {}
    for mode in MODES:
        counts: Counter[str] = Counter()
        metadata: dict[str, dict[str, Any]] = {}
        for fold in selected.values():
            for candidate in fold[mode]:
                name = candidate_name(candidate)
                counts[name] += 1
                metadata[name] = candidate
        frequencies[mode] = [
            {
                "candidate": name,
                "folds_selected": count,
                **metadata[name],
            }
            for name, count in counts.most_common()
        ]

    component_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        component_rows[(row["mode"], candidate_name(row))].append(row)
    component_summary: dict[str, list[dict[str, Any]]] = {mode: [] for mode in MODES}
    for (mode, name), entries in component_rows.items():
        exact = torch.tensor([entry["exact_patch_score"] for entry in entries])
        relp = torch.tensor([entry["relp_score"] for entry in entries])
        attribution = torch.tensor([entry["attribution_score"] for entry in entries])
        component_summary[mode].append(
            {
                "candidate": name,
                "kind": entries[0]["kind"],
                "n": len(entries),
                "mean_exact_patch_score": float(exact.mean()),
                "mean_absolute_exact_patch_score": float(exact.abs().mean()),
                "mean_relp_score": float(relp.mean()),
                "mean_attribution_score": float(attribution.mean()),
            }
        )
    for entries in component_summary.values():
        entries.sort(
            key=lambda entry: entry["mean_absolute_exact_patch_score"], reverse=True
        )

    analysis = {
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "resampling_unit": "matched relation pair",
            "correlation_difference": uncertainty,
        },
        "candidate_selection_frequency": frequencies,
        "component_validation": component_summary,
    }
    (args.results_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()
