"""Directly test country-capital candidate heads on element-symbol retrieval."""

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
        "--scores", type=Path, default=directory / "full_results/all_pair_scores.pt"
    )
    parser.add_argument(
        "--selected", type=Path, default=directory / "full_results/selected_candidates.json"
    )
    parser.add_argument(
        "--output", type=Path, default=directory / "full_results/country_head_test.json"
    )
    parser.add_argument("--candidates", nargs="+", default=["24.26", "31.3"])
    parser.add_argument("--relation", default="chemical element -> symbol")
    parser.add_argument(
        "--prompt-template", default="The chemical symbol for {element} is"
    )
    return parser.parse_args()


def load_pairs(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def metric(logits: torch.Tensor, clean_ids: torch.Tensor, counterfactual_ids: torch.Tensor):
    batch = torch.arange(logits.shape[0], device=logits.device)
    return (
        logits[batch, -1, clean_ids]
        - logits[batch, -1, counterfactual_ids]
    ).float()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    candidates = [
        tuple(int(part) for part in candidate.split(".")) for candidate in args.candidates
    ]
    pairs = load_pairs(args.pairs)
    clean_tokens = torch.tensor([pair["clean"]["input_ids"] for pair in pairs], device="cuda")
    counterfactual_tokens = torch.tensor(
        [pair["counterfactual"]["input_ids"] for pair in pairs], device="cuda"
    )
    clean_ids = torch.tensor(
        [pair["clean"]["answer_token_id"] for pair in pairs], device="cuda"
    )
    counterfactual_ids = torch.tensor(
        [pair["counterfactual"]["answer_token_id"] for pair in pairs], device="cuda"
    )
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
    model.set_use_attn_result(True)
    names = {
        f"blocks.{layer}.attn.hook_result" for layer, _ in candidates
    } | {
        f"blocks.{layer}.attn.hook_pattern" for layer, _ in candidates
    }
    clean_logits, clean_cache = model.run_with_cache(
        clean_tokens,
        return_type="logits",
        names_filter=lambda name: name in names,
    )
    counterfactual_logits = model(counterfactual_tokens, return_type="logits")
    clean_values = metric(clean_logits, clean_ids, counterfactual_ids)
    counterfactual_values = metric(counterfactual_logits, clean_ids, counterfactual_ids)
    denominators = clean_values - counterfactual_values

    pair_scores = torch.load(args.scores, map_location="cpu", weights_only=False)
    mean_abs_relp = torch.stack(
        [score["relp"]["output"]["heads"].abs() for score in pair_scores]
    ).mean(dim=0)
    mean_relp = torch.stack(
        [score["relp"]["output"]["heads"] for score in pair_scores]
    ).mean(dim=0)
    selected = json.loads(args.selected.read_text(encoding="utf-8"))

    rows = []
    batch_indices = torch.arange(len(pairs), device="cuda")
    for layer, head in candidates:
        component = f"blocks.{layer}.attn.hook_result"
        clean_activation = clean_cache[component]

        def patch_output(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            patched = value.clone()
            patched[:, -1, head, :] = clean_activation[:, -1, head, :]
            return patched

        def patch_all(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            patched = value.clone()
            patched[:, :, head, :] = clean_activation[:, :, head, :]
            return patched

        output_logits = model.run_with_hooks(
            counterfactual_tokens,
            return_type="logits",
            fwd_hooks=[(component, patch_output)],
        )
        all_logits = model.run_with_hooks(
            counterfactual_tokens,
            return_type="logits",
            fwd_hooks=[(component, patch_all)],
        )
        output_recovery = (
            metric(output_logits, clean_ids, counterfactual_ids) - counterfactual_values
        ) / denominators
        all_recovery = (
            metric(all_logits, clean_ids, counterfactual_ids) - counterfactual_values
        ) / denominators

        pattern = clean_cache[f"blocks.{layer}.attn.hook_pattern"]
        subject_attention = pattern[batch_indices, head, -1, subject_positions].float()
        relp_rank = int(
            (mean_abs_relp.flatten() > mean_abs_relp[layer, head]).sum()
        ) + 1
        folds_selected = sum(
            any(
                candidate["kind"] == "head"
                and candidate["layer"] == layer
                and candidate["head"] == head
                for candidate in fold["output"]
            )
            for fold in selected.values()
        )
        rows.append(
            {
                "candidate": f"L{layer}H{head}",
                "num_pairs": len(pairs),
                "mean_output_position_recovery": float(output_recovery.mean()),
                "median_output_position_recovery": float(output_recovery.median()),
                "positive_output_recovery_fraction": float(
                    (output_recovery > 0).float().mean()
                ),
                "mean_all_position_recovery": float(all_recovery.mean()),
                "mean_output_to_subject_attention": float(subject_attention.mean()),
                "mean_output_relp_score": float(mean_relp[layer, head]),
                "relp_rank_of_1152_heads": relp_rank,
                "output_folds_selected": folds_selected,
            }
        )

    result = {
        "relation": args.relation,
        "prompt_template": args.prompt_template,
        "candidate_origin": "cross-relation experiment",
        "results": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
