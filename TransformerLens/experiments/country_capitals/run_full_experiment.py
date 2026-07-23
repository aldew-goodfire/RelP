"""Run held-out RelP, attribution, and exact-patching comparisons on all pairs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch

from transformer_lens import HookedTransformer


MODES = ("all", "subject", "output")
HOOK_SUFFIXES = ("attn.hook_result", "hook_mlp_out")


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument("--pairs", type=Path, default=directory / "data/matched_pairs.jsonl")
    parser.add_argument("--output-dir", type=Path, default=directory / "full_results")
    parser.add_argument("--num-pairs", type=int, default=43)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def load_pairs(path: Path, limit: int) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for _, line in zip(range(limit), handle)]


def is_target_hook(name: str) -> bool:
    return name.endswith(HOOK_SUFFIXES)


def pair_metric(
    logits: torch.Tensor, clean_answer: int, counterfactual_answer: int
) -> torch.Tensor:
    return logits[..., -1, clean_answer] - logits[..., -1, counterfactual_answer]


def layer_from_name(name: str) -> int:
    match = re.match(r"blocks\.(\d+)\.", name)
    if match is None:
        raise ValueError(f"Cannot extract layer from {name}")
    return int(match.group(1))


@torch.inference_mode()
def clean_forward(
    model: HookedTransformer,
    tokens: torch.Tensor,
    clean_answer: int,
    counterfactual_answer: int,
) -> tuple[float, dict[str, torch.Tensor]]:
    model.cfg.use_lrp = False
    logits, cache = model.run_with_cache(
        tokens,
        return_type="logits",
        names_filter=is_target_hook,
    )
    value = pair_metric(logits, clean_answer, counterfactual_answer)
    return float(value), {name: activation.cpu() for name, activation in cache.items()}


def forward_backward(
    model: HookedTransformer,
    tokens: torch.Tensor,
    clean_answer: int,
    counterfactual_answer: int,
    use_lrp: bool,
) -> tuple[float, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    model.cfg.use_lrp = use_lrp
    model.reset_hooks()
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def save_activation(value: torch.Tensor, hook: Any) -> None:
        activations[hook.name] = value.detach().cpu()

    def save_gradient(value: torch.Tensor, hook: Any) -> None:
        gradients[hook.name] = value.detach().cpu()

    model.add_hook(is_target_hook, save_activation, "fwd")
    model.add_hook(is_target_hook, save_gradient, "bwd")
    value = pair_metric(
        model(tokens, return_type="logits"),
        clean_answer,
        counterfactual_answer,
    )
    value.backward()
    model.reset_hooks()
    model.zero_grad(set_to_none=True)
    return float(value.detach()), activations, gradients


def reduce_scores(
    model: HookedTransformer,
    clean: dict[str, torch.Tensor],
    counterfactual: dict[str, torch.Tensor],
    gradients: dict[str, torch.Tensor],
    denominator: float,
    subject_position: int,
) -> dict[str, dict[str, torch.Tensor]]:
    result = {
        mode: {
            "heads": torch.zeros(model.cfg.n_layers, model.cfg.n_heads),
            "mlps": torch.zeros(model.cfg.n_layers),
        }
        for mode in MODES
    }
    for name, gradient in gradients.items():
        layer = layer_from_name(name)
        score = gradient.float() * (clean[name].float() - counterfactual[name].float())
        score = score / denominator
        if name.endswith("attn.hook_result"):
            by_position = score.sum(dim=(0, 3))
            result["all"]["heads"][layer] = by_position.sum(dim=0)
            result["subject"]["heads"][layer] = by_position[subject_position]
            result["output"]["heads"][layer] = by_position[-1]
        elif name.endswith("hook_mlp_out"):
            by_position = score.sum(dim=(0, 2))
            result["all"]["mlps"][layer] = by_position.sum()
            result["subject"]["mlps"][layer] = by_position[subject_position]
            result["output"]["mlps"][layer] = by_position[-1]
    return result


def select_candidates(
    scores: list[dict[str, Any]],
    train_indices: list[int],
    mode: str,
    top_k: int,
) -> list[dict[str, Any]]:
    mean_heads = torch.stack(
        [scores[index]["relp"][mode]["heads"].abs() for index in train_indices]
    ).mean(dim=0)
    mean_mlps = torch.stack(
        [scores[index]["relp"][mode]["mlps"].abs() for index in train_indices]
    ).mean(dim=0)

    candidates: list[dict[str, Any]] = []
    for flat_index in mean_heads.flatten().topk(top_k).indices.tolist():
        layer = flat_index // mean_heads.shape[1]
        head = flat_index % mean_heads.shape[1]
        candidates.append(
            {
                "kind": "head",
                "layer": layer,
                "head": head,
                "component": f"blocks.{layer}.attn.hook_result",
                "train_mean_abs_relp": float(mean_heads[layer, head]),
            }
        )
    for layer in mean_mlps.topk(top_k).indices.tolist():
        candidates.append(
            {
                "kind": "mlp",
                "layer": layer,
                "head": None,
                "component": f"blocks.{layer}.hook_mlp_out",
                "train_mean_abs_relp": float(mean_mlps[layer]),
            }
        )
    return candidates


def candidate_score(
    pair_score: dict[str, Any],
    method: str,
    mode: str,
    candidate: dict[str, Any],
) -> float:
    layer = candidate["layer"]
    if candidate["kind"] == "head":
        return float(pair_score[method][mode]["heads"][layer, candidate["head"]])
    return float(pair_score[method][mode]["mlps"][layer])


@torch.inference_mode()
def exact_patch_batch(
    model: HookedTransformer,
    clean_tokens: torch.Tensor,
    counterfactual_tokens: torch.Tensor,
    clean_answer: int,
    counterfactual_answer: int,
    candidates: list[dict[str, Any]],
    mode: str,
    subject_position: int,
    counterfactual_value: float,
    denominator: float,
) -> list[float]:
    names = {candidate["component"] for candidate in candidates}
    _, clean_cache = model.run_with_cache(
        clean_tokens,
        return_type="logits",
        names_filter=lambda name: name in names,
    )
    hooks = []
    for component in names:
        entries = [
            (batch_index, candidate)
            for batch_index, candidate in enumerate(candidates)
            if candidate["component"] == component
        ]
        clean_activation = clean_cache[component]

        def patch(
            value: torch.Tensor,
            hook: Any,
            entries: list[tuple[int, dict[str, Any]]] = entries,
            clean_activation: torch.Tensor = clean_activation,
        ) -> torch.Tensor:
            del hook
            patched = value.clone()
            for batch_index, candidate in entries:
                positions: Any
                if mode == "all":
                    positions = slice(None)
                elif mode == "subject":
                    positions = subject_position
                else:
                    positions = -1
                if candidate["kind"] == "head":
                    head = candidate["head"]
                    patched[batch_index, positions, head, :] = clean_activation[
                        0, positions, head, :
                    ]
                else:
                    patched[batch_index, positions, :] = clean_activation[0, positions, :]
            return patched

        hooks.append((component, patch))

    batch_tokens = counterfactual_tokens.repeat(len(candidates), 1)
    logits = model.run_with_hooks(batch_tokens, return_type="logits", fwd_hooks=hooks)
    patched_values = pair_metric(logits, clean_answer, counterfactual_answer)
    recoveries = (patched_values.float().cpu() - counterfactual_value) / denominator
    return recoveries.tolist()


def pearson(x: list[float], y: list[float]) -> float:
    x_tensor = torch.tensor(x)
    y_tensor = torch.tensor(y)
    if x_tensor.std() == 0 or y_tensor.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([x_tensor, y_tensor]))[0, 1])


def summarize_validation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        summary[mode] = {}
        for kind in ("all", "head", "mlp"):
            selected = (
                mode_rows
                if kind == "all"
                else [row for row in mode_rows if row["kind"] == kind]
            )
            exact = [row["exact_patch_score"] for row in selected]
            relp = [row["relp_score"] for row in selected]
            attribution = [row["attribution_score"] for row in selected]
            summary[mode][kind] = {
                "n": len(selected),
                "relp_exact_pearson": pearson(relp, exact),
                "attribution_exact_pearson": pearson(attribution, exact),
                "relp_mae": float(torch.tensor(relp).sub(torch.tensor(exact)).abs().mean()),
                "attribution_mae": float(
                    torch.tensor(attribution).sub(torch.tensor(exact)).abs().mean()
                ),
                "relp_sign_agreement": sum(
                    (predicted >= 0) == (actual >= 0)
                    for predicted, actual in zip(relp, exact)
                )
                / len(selected),
                "attribution_sign_agreement": sum(
                    (predicted >= 0) == (actual >= 0)
                    for predicted, actual in zip(attribution, exact)
                )
                / len(selected),
            }
    return summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(args.pairs, args.num_pairs)
    if len(pairs) < args.folds:
        raise ValueError("Number of pairs must be at least the number of folds")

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
    model.cfg.LRP_rules = ["LN-rule", "Identity-rule", "Half-rule", "AH-rule"]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.embed.W_E.requires_grad_(True)

    scores: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs):
        clean_tokens = torch.tensor([pair["clean"]["input_ids"]], device="cuda")
        counterfactual_tokens = torch.tensor(
            [pair["counterfactual"]["input_ids"]], device="cuda"
        )
        clean_answer = pair["clean"]["answer_token_id"]
        counterfactual_answer = pair["counterfactual"]["answer_token_id"]
        subject_position = pair["clean"]["subject_position"]

        clean_value, clean_cache = clean_forward(
            model, clean_tokens, clean_answer, counterfactual_answer
        )
        counterfactual_value, counterfactual_cache, relp_gradients = forward_backward(
            model,
            counterfactual_tokens,
            clean_answer,
            counterfactual_answer,
            use_lrp=True,
        )
        _, _, attribution_gradients = forward_backward(
            model,
            counterfactual_tokens,
            clean_answer,
            counterfactual_answer,
            use_lrp=False,
        )
        denominator = clean_value - counterfactual_value
        scores.append(
            {
                "pair_id": pair["pair_id"],
                "clean_value": clean_value,
                "counterfactual_value": counterfactual_value,
                "denominator": denominator,
                "relp": reduce_scores(
                    model,
                    clean_cache,
                    counterfactual_cache,
                    relp_gradients,
                    denominator,
                    subject_position,
                ),
                "attribution": reduce_scores(
                    model,
                    clean_cache,
                    counterfactual_cache,
                    attribution_gradients,
                    denominator,
                    subject_position,
                ),
            }
        )
        print(f"Scored pair {index + 1}/{len(pairs)}", flush=True)

    torch.save(scores, args.output_dir / "all_pair_scores.pt")

    validation_rows: list[dict[str, Any]] = []
    selected_by_fold: dict[str, Any] = {}
    model.cfg.use_lrp = False
    for fold in range(args.folds):
        train_indices = [
            index for index in range(len(pairs)) if index % args.folds != fold
        ]
        test_indices = [
            index for index in range(len(pairs)) if index % args.folds == fold
        ]
        selected_by_fold[str(fold)] = {}
        for mode in MODES:
            candidates = select_candidates(scores, train_indices, mode, args.top_k)
            selected_by_fold[str(fold)][mode] = candidates
            for index in test_indices:
                pair = pairs[index]
                clean_tokens = torch.tensor([pair["clean"]["input_ids"]], device="cuda")
                counterfactual_tokens = torch.tensor(
                    [pair["counterfactual"]["input_ids"]], device="cuda"
                )
                clean_answer = pair["clean"]["answer_token_id"]
                counterfactual_answer = pair["counterfactual"]["answer_token_id"]
                exact_scores = exact_patch_batch(
                    model,
                    clean_tokens,
                    counterfactual_tokens,
                    clean_answer,
                    counterfactual_answer,
                    candidates,
                    mode,
                    pair["clean"]["subject_position"],
                    scores[index]["counterfactual_value"],
                    scores[index]["denominator"],
                )
                for candidate, exact_score in zip(candidates, exact_scores):
                    validation_rows.append(
                        {
                            "fold": fold,
                            "pair_id": pair["pair_id"],
                            "clean_subject": pair["clean"].get(
                                "country", pair["clean"].get("subject")
                            ),
                            "counterfactual_subject": pair["counterfactual"].get(
                                "country", pair["counterfactual"].get("subject")
                            ),
                            "mode": mode,
                            **candidate,
                            "relp_score": candidate_score(
                                scores[index], "relp", mode, candidate
                            ),
                            "attribution_score": candidate_score(
                                scores[index], "attribution", mode, candidate
                            ),
                            "exact_patch_score": exact_score,
                        }
                    )
            print(f"Validated fold {fold + 1}/{args.folds}, mode {mode}", flush=True)

    summary = {
        "model": args.model,
        "num_pairs": len(pairs),
        "folds": args.folds,
        "top_k_heads_and_mlps": args.top_k,
        "candidate_selection": "mean absolute RelP on training folds only",
        "validation": summarize_validation(validation_rows),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "selected_candidates.json").write_text(
        json.dumps(selected_by_fold, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "validation_rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in validation_rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
