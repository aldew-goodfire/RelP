"""Directly decompose L24H26 into routing (QK) and content (OV) effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
from transformer_lens import HookedTransformer

from run_path_patching import load_examples, metric, position_tensor, stratified_examples


Direction = Literal["restore", "corrupt"]
Hook = tuple[str, Callable[[torch.Tensor, Any], torch.Tensor]]

LAYER = 24
HEAD = 26
RANDOM_SEED = 37
NAMES = {
    "q": f"blocks.{LAYER}.attn.hook_q",
    "k": f"blocks.{LAYER}.attn.hook_k",
    "v": f"blocks.{LAYER}.attn.hook_v",
    "pattern": f"blocks.{LAYER}.attn.hook_pattern",
    "z": f"blocks.{LAYER}.attn.hook_z",
    "result": f"blocks.{LAYER}.attn.hook_result",
}
CONDITIONS = (
    "pattern",
    "value_changed",
    "value_all",
    "pattern_value_changed",
    "pattern_value_all",
    "full_z",
    "full_result",
    "q",
    "k_changed",
    "k_all",
    "qk_changed",
    "qk_all",
)


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument(
        "--examples", type=Path, default=directory / "data/factorial_examples.jsonl"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=directory / "results/qkov_decomposition.json",
    )
    parser.add_argument("--max-examples", type=int, default=24)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--templates", nargs="+", default=["lookup", "fact"])
    parser.add_argument(
        "--interventions",
        nargs="+",
        default=["subject", "relation", "combined"],
    )
    return parser.parse_args()


def changed_positions(
    examples: list[dict[str, Any]], side: str, intervention: str, device: str
) -> list[torch.Tensor]:
    positions = []
    if intervention in ("subject", "combined"):
        positions.append(position_tensor(examples, side, "subject", device))
    if intervention in ("relation", "combined"):
        positions.append(position_tensor(examples, side, "relation", device))
    return positions


def patch_positions(
    recipient: torch.Tensor,
    donor: torch.Tensor,
    recipient_positions: list[torch.Tensor],
    donor_positions: list[torch.Tensor],
    donor_indices: torch.Tensor,
    head: int,
) -> torch.Tensor:
    patched = recipient.clone()
    batch = torch.arange(recipient.shape[0], device=recipient.device)
    donor = donor.to(recipient.device)
    for recipient_position, donor_position in zip(
        recipient_positions, donor_positions
    ):
        patched[batch, recipient_position, head, :] = donor[
            donor_indices, donor_position[donor_indices], head, :
        ]
    return patched


def summarize(values: torch.Tensor) -> dict[str, Any]:
    array = values.detach().float().cpu().numpy()
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "positive_fraction": float((array > 0).mean()),
        "values": [float(value) for value in array],
    }


def bootstrap_interval(
    values: np.ndarray, rng: np.random.Generator, samples: int
) -> list[float]:
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def make_hooks(
    condition: str,
    recipient_cache: Any,
    donor_cache: Any,
    examples: list[dict[str, Any]],
    recipient_side: str,
    donor_side: str,
    intervention: str,
    donor_indices: torch.Tensor,
    kv_head: int,
    query_group: range,
    device: str,
) -> list[Hook]:
    batch = torch.arange(len(examples), device=device)
    output = torch.full((len(examples),), -1, device=device, dtype=torch.long)
    recipient_changed = changed_positions(
        examples, recipient_side, intervention, device
    )
    donor_changed = changed_positions(examples, donor_side, intervention, device)

    def donor_tensor(name: str) -> torch.Tensor:
        return donor_cache[NAMES[name]].to(device)

    def patch_pattern(value: torch.Tensor, hook: Any) -> torch.Tensor:
        del hook
        patched = value.clone()
        donor = donor_tensor("pattern")
        patched[batch, HEAD, output, :] = donor[
            donor_indices, HEAD, output[donor_indices], :
        ]
        return patched

    def mixed_values(all_positions: bool) -> torch.Tensor:
        mixed = recipient_cache[NAMES["v"]].to(device).clone()
        donor = donor_tensor("v")
        if all_positions:
            mixed[:, :, kv_head, :] = donor[donor_indices, :, kv_head, :]
        else:
            mixed = patch_positions(
                mixed,
                donor,
                recipient_changed,
                donor_changed,
                donor_indices,
                kv_head,
            )
        return mixed

    def z_from(
        use_donor_pattern: bool, all_value_positions: bool
    ) -> torch.Tensor:
        pattern = (
            donor_tensor("pattern")[donor_indices, HEAD, -1, :]
            if use_donor_pattern
            else recipient_cache[NAMES["pattern"]].to(device)[:, HEAD, -1, :]
        )
        values = mixed_values(all_value_positions)[:, :, kv_head, :]
        return torch.einsum("bk,bkd->bd", pattern.to(values.dtype), values)

    def patch_z_with(replacement: torch.Tensor) -> Hook:
        def patch_z(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            patched = value.clone()
            patched[batch, output, HEAD, :] = replacement.to(value.dtype)
            return patched

        return NAMES["z"], patch_z

    def patch_result(value: torch.Tensor, hook: Any) -> torch.Tensor:
        del hook
        patched = value.clone()
        donor = donor_tensor("result")
        patched[batch, output, HEAD, :] = donor[
            donor_indices, output[donor_indices], HEAD, :
        ]
        return patched

    def patch_q(value: torch.Tensor, hook: Any) -> torch.Tensor:
        del hook
        patched = value.clone()
        donor = donor_tensor("q")
        patched[batch, output, HEAD, :] = donor[
            donor_indices, output[donor_indices], HEAD, :
        ]
        return patched

    def patch_k(all_positions: bool) -> Hook:
        def patch(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            donor = donor_tensor("k")
            if all_positions:
                patched = value.clone()
                patched[:, :, kv_head, :] = donor[donor_indices, :, kv_head, :]
                return patched
            return patch_positions(
                value,
                donor,
                recipient_changed,
                donor_changed,
                donor_indices,
                kv_head,
            )

        return NAMES["k"], patch

    def isolate_k_pattern(value: torch.Tensor, hook: Any) -> torch.Tensor:
        del hook
        recomputed_target = value[:, HEAD, -1, :].clone()
        patched = value.clone()
        recipient = recipient_cache[NAMES["pattern"]].to(value.device)
        patched[:, query_group, :, :] = recipient[:, query_group, :, :]
        patched[:, HEAD, -1, :] = recomputed_target
        return patched

    if condition == "pattern":
        return [(NAMES["pattern"], patch_pattern)]
    if condition == "value_changed":
        return [patch_z_with(z_from(False, False))]
    if condition == "value_all":
        return [patch_z_with(z_from(False, True))]
    if condition == "pattern_value_changed":
        return [patch_z_with(z_from(True, False))]
    if condition == "pattern_value_all":
        return [patch_z_with(z_from(True, True))]
    if condition == "full_z":
        replacement = donor_tensor("z")[donor_indices, -1, HEAD, :]
        return [patch_z_with(replacement)]
    if condition == "full_result":
        return [(NAMES["result"], patch_result)]
    if condition == "q":
        return [(NAMES["q"], patch_q)]
    if condition in ("k_changed", "k_all", "qk_changed", "qk_all"):
        hooks: list[Hook] = []
        if condition.startswith("qk"):
            hooks.append((NAMES["q"], patch_q))
        hooks.extend(
            [
                patch_k(condition.endswith("all")),
                (NAMES["pattern"], isolate_k_pattern),
            ]
        )
        return hooks
    raise ValueError(f"Unknown condition: {condition}")


@torch.inference_mode()
def run_group(
    model: HookedTransformer,
    examples: list[dict[str, Any]],
    template: str,
    intervention: str,
) -> dict[str, Any]:
    device = str(model.cfg.device)
    clean_tokens = torch.tensor(
        [example["clean"]["input_ids"] for example in examples], device=device
    )
    counterfactual_tokens = torch.tensor(
        [example["counterfactual"]["input_ids"] for example in examples],
        device=device,
    )
    if clean_tokens.shape != counterfactual_tokens.shape:
        raise ValueError("Direct decomposition requires equal-length paired prompts")
    clean_ids = torch.tensor(
        [example["clean"]["answer_token_id"] for example in examples], device=device
    )
    counterfactual_ids = torch.tensor(
        [example["counterfactual"]["answer_token_id"] for example in examples],
        device=device,
    )
    cache_names = set(NAMES.values())
    clean_logits, clean_cache = model.run_with_cache(
        clean_tokens, return_type="logits", names_filter=lambda name: name in cache_names
    )
    counterfactual_logits, counterfactual_cache = model.run_with_cache(
        counterfactual_tokens,
        return_type="logits",
        names_filter=lambda name: name in cache_names,
    )
    clean_values = metric(clean_logits, clean_ids, counterfactual_ids)
    counterfactual_values = metric(
        counterfactual_logits, clean_ids, counterfactual_ids
    )
    denominator = clean_values - counterfactual_values
    if not bool((denominator.abs() > 1e-3).all()):
        raise ValueError("Near-zero clean/counterfactual denominator")

    n_kv_heads = model.cfg.n_key_value_heads
    if n_kv_heads is None:
        n_kv_heads = model.cfg.n_heads
    group_size = model.cfg.n_heads // n_kv_heads
    kv_head = HEAD // group_size
    query_group = range(kv_head * group_size, (kv_head + 1) * group_size)
    batch = torch.arange(len(examples), device=device)
    scores: dict[str, Any] = {}

    for shuffled in (False, True):
        donor_indices = torch.roll(batch, shifts=1) if shuffled else batch
        suffix = "_shuffled" if shuffled else ""
        for condition in CONDITIONS:
            direction_values = []
            for direction in ("restore", "corrupt"):
                restoring = direction == "restore"
                recipient_tokens = (
                    counterfactual_tokens if restoring else clean_tokens
                )
                recipient_cache = (
                    counterfactual_cache if restoring else clean_cache
                )
                donor_cache = clean_cache if restoring else counterfactual_cache
                recipient_side = "counterfactual" if restoring else "clean"
                donor_side = "clean" if restoring else "counterfactual"
                hooks = make_hooks(
                    condition,
                    recipient_cache,
                    donor_cache,
                    examples,
                    recipient_side,
                    donor_side,
                    intervention,
                    donor_indices,
                    kv_head,
                    query_group,
                    device,
                )
                logits = model.run_with_hooks(
                    recipient_tokens, return_type="logits", fwd_hooks=hooks
                )
                patched = metric(logits, clean_ids, counterfactual_ids)
                recovery = (
                    (patched - counterfactual_values) / denominator
                    if restoring
                    else (clean_values - patched) / denominator
                )
                scores[f"{condition}{suffix}_{direction}"] = summarize(recovery)
                direction_values.append(recovery)
            scores[f"{condition}{suffix}_bidirectional"] = summarize(
                (direction_values[0] + direction_values[1]) / 2
            )
            print(
                f"  {condition}{suffix}: "
                f"{scores[f'{condition}{suffix}_bidirectional']['mean']:+.4f}",
                flush=True,
            )

    return {
        "template": template,
        "intervention": intervention,
        "num_examples": len(examples),
        "example_ids": [example["example_id"] for example in examples],
        "kv_head": kv_head,
        "shared_query_heads": list(query_group),
        "baseline_denominator": summarize(denominator),
        "scores": scores,
    }


def add_analysis(
    groups: list[dict[str, Any]], seed: int, bootstrap_samples: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    summaries = []
    for group in groups:
        for condition in CONDITIONS:
            values = np.asarray(
                group["scores"][f"{condition}_bidirectional"]["values"],
                dtype=np.float64,
            )
            shuffled = np.asarray(
                group["scores"][f"{condition}_shuffled_bidirectional"]["values"],
                dtype=np.float64,
            )
            difference = values - shuffled
            summaries.append(
                {
                    "template": group["template"],
                    "intervention": group["intervention"],
                    "condition": condition,
                    "n": len(values),
                    "mean_recovery": float(values.mean()),
                    "mean_recovery_95_ci": bootstrap_interval(
                        values, rng, bootstrap_samples
                    ),
                    "positive_fraction": float((values > 0).mean()),
                    "shuffled_mean": float(shuffled.mean()),
                    "mean_above_shuffled": float(difference.mean()),
                    "above_shuffled_95_ci": bootstrap_interval(
                        difference, rng, bootstrap_samples
                    ),
                }
            )
    return {
        "bootstrap_samples": bootstrap_samples,
        "unit": "matched factorial example",
        "primary_effect": "mean of clean-restoration and clean-corruption normalized recovery",
        "summaries": summaries,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    examples = load_examples(args.examples)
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

    groups = []
    for template in args.templates:
        for intervention in args.interventions:
            selected = stratified_examples(
                examples, intervention, template, args.max_examples
            )
            if not selected:
                continue
            print(f"{template}/{intervention} n={len(selected)}", flush=True)
            groups.append(
                run_group(model, selected, template, intervention)
            )

    output = {
        "model": args.model,
        "layer": LAYER,
        "head": HEAD,
        "seed": args.seed,
        "max_examples_per_group": args.max_examples,
        "conditions": list(CONDITIONS),
        "gqa_note": (
            "L24H26 uses KV group 6. K interventions reset the other shared-query "
            "attention patterns and all non-output H26 patterns to recipient values; "
            "V effects are constructed directly at H26's output-position hook_z."
        ),
        "groups": groups,
        "analysis": add_analysis(groups, args.seed, args.bootstrap_samples),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
