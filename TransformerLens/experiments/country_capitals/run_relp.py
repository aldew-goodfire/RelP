"""Run Relevance Patching on matched country-capital pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from transformer_lens import HookedTransformer


COMPONENT_SUFFIXES = (
    "hook_resid_pre",
    "hook_attn_out",
    "hook_mlp_out",
    "attn.hook_result",
)


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument("--pairs", type=Path, default=directory / "data/matched_pairs.jsonl")
    parser.add_argument("--output-dir", type=Path, default=directory / "results")
    parser.add_argument("--num-pairs", type=int, default=1)
    return parser.parse_args()


def load_pairs(path: Path, limit: int) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for _, line in zip(range(limit), handle)]


def is_component_hook(name: str) -> bool:
    return name.endswith(COMPONENT_SUFFIXES)


def metric(logits: torch.Tensor, clean_answer: int, counterfactual_answer: int) -> torch.Tensor:
    return logits[0, -1, clean_answer] - logits[0, -1, counterfactual_answer]


def cache_forward_and_backward(
    model: HookedTransformer,
    tokens: torch.Tensor,
    clean_answer: int,
    counterfactual_answer: int,
) -> tuple[float, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model.reset_hooks()
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def save_activation(value: torch.Tensor, hook: Any) -> None:
        activations[hook.name] = value.detach().cpu()

    def save_gradient(value: torch.Tensor, hook: Any) -> None:
        gradients[hook.name] = value.detach().cpu()

    model.add_hook(is_component_hook, save_activation, "fwd")
    model.add_hook(is_component_hook, save_gradient, "bwd")
    value = metric(model(tokens, return_type="logits"), clean_answer, counterfactual_answer)
    value.backward()
    model.reset_hooks()
    return float(value.detach()), activations, gradients


@torch.inference_mode()
def cache_forward(
    model: HookedTransformer,
    tokens: torch.Tensor,
    clean_answer: int,
    counterfactual_answer: int,
) -> tuple[float, dict[str, torch.Tensor]]:
    logits, cache = model.run_with_cache(
        tokens,
        return_type="logits",
        names_filter=is_component_hook,
    )
    value = metric(logits, clean_answer, counterfactual_answer)
    return float(value), {name: activation.cpu() for name, activation in cache.items()}


def component_scores(
    clean: dict[str, torch.Tensor],
    counterfactual: dict[str, torch.Tensor],
    gradients: dict[str, torch.Tensor],
    denominator: float,
) -> dict[str, torch.Tensor]:
    scores = {}
    for name, gradient in gradients.items():
        if name not in clean or name not in counterfactual:
            continue
        score = gradient * (clean[name] - counterfactual[name])
        scores[name] = score / denominator if denominator != 0 else score
    return scores


def summarize(scores: dict[str, torch.Tensor], top_k: int = 20) -> dict[str, list[dict[str, Any]]]:
    rankings: dict[str, list[dict[str, Any]]] = {
        "heads": [],
        "mlp_outputs": [],
        "attention_outputs": [],
        "residual_stream": [],
    }
    for name, score in scores.items():
        if name.endswith("attn.hook_result"):
            reduced = score.sum(dim=(0, 1, 3))
            for head, value in enumerate(reduced):
                rankings["heads"].append(
                    {"component": name, "head": head, "score": float(value)}
                )
        else:
            row = {"component": name, "score": float(score.sum())}
            if name.endswith("hook_mlp_out"):
                rankings["mlp_outputs"].append(row)
            elif name.endswith("hook_attn_out"):
                rankings["attention_outputs"].append(row)
            elif name.endswith("hook_resid_pre"):
                rankings["residual_stream"].append(row)
    for rows in rankings.values():
        rows.sort(key=lambda row: abs(row["score"]), reverse=True)
        del rows[top_k:]
    return rankings


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.pairs, args.num_pairs)
    if not pairs:
        raise ValueError(f"No pairs found in {args.pairs}")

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
    model.cfg.use_attn_result = True
    model.set_use_attn_result(True)
    model.cfg.use_lrp = True
    model.cfg.LRP_rules = ["LN-rule", "Identity-rule", "Half-rule", "AH-rule"]

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.embed.W_E.requires_grad_(True)

    all_results = []
    for pair in pairs:
        clean_tokens = torch.tensor([pair["clean"]["input_ids"]], device="cuda")
        counterfactual_tokens = torch.tensor(
            [pair["counterfactual"]["input_ids"]], device="cuda"
        )
        clean_answer = pair["clean"]["answer_token_id"]
        counterfactual_answer = pair["counterfactual"]["answer_token_id"]

        clean_value, clean_cache = cache_forward(
            model, clean_tokens, clean_answer, counterfactual_answer
        )
        counterfactual_value, counterfactual_cache, gradients = cache_forward_and_backward(
            model,
            counterfactual_tokens,
            clean_answer,
            counterfactual_answer,
        )
        denominator = clean_value - counterfactual_value
        scores = component_scores(
            clean_cache,
            counterfactual_cache,
            gradients,
            denominator,
        )
        result = {
            "pair_id": pair["pair_id"],
            "clean_country": pair["clean"]["country"],
            "counterfactual_country": pair["counterfactual"]["country"],
            "clean_value": clean_value,
            "counterfactual_value": counterfactual_value,
            "denominator": denominator,
            "rankings": summarize(scores),
        }
        torch.save(scores, args.output_dir / f"pair_{pair['pair_id']}_scores.pt")
        all_results.append(result)
        model.zero_grad(set_to_none=True)

    (args.output_dir / "summary.json").write_text(
        json.dumps(all_results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
