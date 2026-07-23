"""Measure whether candidate heads attend from the output token to the country token."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from transformer_lens import HookedTransformer


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument("--pairs", type=Path, default=directory / "data/matched_pairs.jsonl")
    parser.add_argument(
        "--selected", type=Path, default=directory / "full_results/selected_candidates.json"
    )
    parser.add_argument(
        "--output", type=Path, default=directory / "full_results/attention_analysis.json"
    )
    return parser.parse_args()


def load_pairs(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    args = parse_args()
    pairs = load_pairs(args.pairs)
    tokens = torch.tensor([pair["clean"]["input_ids"] for pair in pairs], device="cuda")
    subject_positions = torch.tensor(
        [pair["clean"]["subject_position"] for pair in pairs], device="cuda"
    )

    model = HookedTransformer.from_pretrained(
        args.model,
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
        fold_value_biases=False,
        default_prepend_bos=False,
        dtype=torch.bfloat16,
        device="cuda",
    ).eval()
    with torch.inference_mode():
        _, cache = model.run_with_cache(
            tokens,
            return_type="logits",
            names_filter=lambda name: name.endswith("attn.hook_pattern"),
        )

    attention = torch.zeros(model.cfg.n_layers, model.cfg.n_heads)
    batch_indices = torch.arange(len(pairs), device="cuda")
    for layer in range(model.cfg.n_layers):
        pattern = cache[f"blocks.{layer}.attn.hook_pattern"]
        to_subject = pattern[batch_indices, :, -1, subject_positions]
        attention[layer] = to_subject.float().mean(dim=0).cpu()

    ranked = []
    for flat_index in attention.flatten().argsort(descending=True).tolist():
        layer = flat_index // model.cfg.n_heads
        head = flat_index % model.cfg.n_heads
        ranked.append(
            {
                "candidate": f"L{layer}H{head}",
                "layer": layer,
                "head": head,
                "mean_output_to_subject_attention": float(attention[layer, head]),
            }
        )

    selected = json.loads(args.selected.read_text(encoding="utf-8"))
    selected_heads = {
        (candidate["layer"], candidate["head"])
        for fold in selected.values()
        for mode in fold.values()
        for candidate in mode
        if candidate["kind"] == "head"
    }
    selected_rows = []
    rank_lookup = {
        (row["layer"], row["head"]): rank + 1 for rank, row in enumerate(ranked)
    }
    for layer, head in sorted(selected_heads):
        selected_rows.append(
            {
                "candidate": f"L{layer}H{head}",
                "mean_output_to_subject_attention": float(attention[layer, head]),
                "rank_of_1152_heads": rank_lookup[(layer, head)],
            }
        )
    selected_rows.sort(key=lambda row: row["rank_of_1152_heads"])

    result = {
        "num_prompts": len(pairs),
        "query_position": "final prompt token (' is')",
        "key_position": "country token",
        "top_heads": ranked[:20],
        "selected_candidate_heads": selected_rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
