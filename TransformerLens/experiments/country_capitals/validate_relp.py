"""Compare RelP and attribution scores with exact activation patches."""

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
    parser.add_argument("--relp-summary", type=Path, default=directory / "results/summary.json")
    parser.add_argument("--output", type=Path, default=directory / "results/validation.json")
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def pair_metric(logits: torch.Tensor, clean_answer: int, counterfactual_answer: int) -> torch.Tensor:
    return logits[0, -1, clean_answer] - logits[0, -1, counterfactual_answer]


def load_first_jsonl(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.loads(next(handle))


def candidate_key(row: dict[str, Any]) -> tuple[str, int | None]:
    return row["component"], row.get("head")


def vanilla_attribution_scores(
    model: HookedTransformer,
    clean_tokens: torch.Tensor,
    counterfactual_tokens: torch.Tensor,
    clean_answer: int,
    counterfactual_answer: int,
    candidate_names: set[str],
    denominator: float,
) -> dict[tuple[str, int | None], float]:
    with torch.inference_mode():
        _, clean_cache = model.run_with_cache(
            clean_tokens,
            return_type="logits",
            names_filter=lambda name: name in candidate_names,
        )

    counterfactual_cache: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def save_activation(value: torch.Tensor, hook: Any) -> None:
        counterfactual_cache[hook.name] = value.detach()

    def save_gradient(value: torch.Tensor, hook: Any) -> None:
        gradients[hook.name] = value.detach()

    names_filter = lambda name: name in candidate_names
    model.add_hook(names_filter, save_activation, "fwd")
    model.add_hook(names_filter, save_gradient, "bwd")
    value = pair_metric(
        model(counterfactual_tokens, return_type="logits"),
        clean_answer,
        counterfactual_answer,
    )
    value.backward()
    model.reset_hooks()

    result: dict[tuple[str, int | None], float] = {}
    for name in candidate_names:
        score = gradients[name] * (clean_cache[name] - counterfactual_cache[name])
        if name.endswith("attn.hook_result"):
            for head, head_score in enumerate(score.sum(dim=(0, 1, 3))):
                result[(name, head)] = float(head_score / denominator)
        else:
            result[(name, None)] = float(score.sum() / denominator)
    return result


@torch.inference_mode()
def exact_patch_score(
    model: HookedTransformer,
    counterfactual_tokens: torch.Tensor,
    clean_activation: torch.Tensor,
    component: str,
    head: int | None,
    clean_answer: int,
    counterfactual_answer: int,
    counterfactual_value: float,
    denominator: float,
) -> float:
    def patch(value: torch.Tensor, hook: Any) -> torch.Tensor:
        del hook
        clean_value = clean_activation.to(value.device)
        if head is None:
            return clean_value
        patched = value.clone()
        patched[:, :, head, :] = clean_value[:, :, head, :]
        return patched

    logits = model.run_with_hooks(
        counterfactual_tokens,
        return_type="logits",
        fwd_hooks=[(component, patch)],
    )
    patched_value = float(pair_metric(logits, clean_answer, counterfactual_answer))
    return (patched_value - counterfactual_value) / denominator


def correlation(rows: list[dict[str, Any]], field: str) -> float:
    exact = torch.tensor([row["exact_patch_score"] for row in rows])
    predicted = torch.tensor([row[field] for row in rows])
    return float(torch.corrcoef(torch.stack([exact, predicted]))[0, 1])


def main() -> None:
    args = parse_args()
    pair = load_first_jsonl(args.pairs)
    relp_result = json.loads(args.relp_summary.read_text(encoding="utf-8"))[0]
    candidate_rows = (
        relp_result["rankings"]["heads"][: args.top_k]
        + relp_result["rankings"]["mlp_outputs"][: args.top_k]
    )
    candidate_names = {row["component"] for row in candidate_rows}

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
    model.cfg.use_lrp = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.embed.W_E.requires_grad_(True)

    clean_tokens = torch.tensor([pair["clean"]["input_ids"]], device="cuda")
    counterfactual_tokens = torch.tensor([pair["counterfactual"]["input_ids"]], device="cuda")
    clean_answer = pair["clean"]["answer_token_id"]
    counterfactual_answer = pair["counterfactual"]["answer_token_id"]

    with torch.inference_mode():
        clean_logits, clean_cache = model.run_with_cache(
            clean_tokens,
            return_type="logits",
            names_filter=lambda name: name in candidate_names,
        )
        counterfactual_logits = model(counterfactual_tokens, return_type="logits")
        clean_value = float(pair_metric(clean_logits, clean_answer, counterfactual_answer))
        counterfactual_value = float(
            pair_metric(counterfactual_logits, clean_answer, counterfactual_answer)
        )
    denominator = clean_value - counterfactual_value

    attribution = vanilla_attribution_scores(
        model,
        clean_tokens,
        counterfactual_tokens,
        clean_answer,
        counterfactual_answer,
        candidate_names,
        denominator,
    )

    rows = []
    for relp_row in candidate_rows:
        component, head = candidate_key(relp_row)
        rows.append(
            {
                **relp_row,
                "relp_score": relp_row["score"],
                "attribution_score": attribution[(component, head)],
                "exact_patch_score": exact_patch_score(
                    model,
                    counterfactual_tokens,
                    clean_cache[component],
                    component,
                    head,
                    clean_answer,
                    counterfactual_answer,
                    counterfactual_value,
                    denominator,
                ),
            }
        )

    result = {
        "pair_id": pair["pair_id"],
        "clean_country": pair["clean"]["country"],
        "counterfactual_country": pair["counterfactual"]["country"],
        "num_candidates": len(rows),
        "relp_exact_pearson": correlation(rows, "relp_score"),
        "attribution_exact_pearson": correlation(rows, "attribution_score"),
        "components": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
