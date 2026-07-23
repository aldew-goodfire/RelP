"""Run bidirectional, two-stage exact path patching with matched controls."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from transformer_lens import HookedTransformer


Position = Literal["subject", "relation", "output"]


@dataclass(frozen=True)
class PathSpec:
    name: str
    family: str
    intervention: str
    source: str
    source_position: Position
    receiver: str
    receiver_position: Position
    source_head: int | None = None
    receiver_head: int | None = None
    random_receiver_head: int | None = None
    random_receiver: str | None = None


def path_specs() -> list[PathSpec]:
    paths = []
    for layer in (0, 8, 23):
        for receiver_kind in ("k", "v"):
            paths.append(
                PathSpec(
                    name=f"MLP{layer}(subject)->L24H26.{receiver_kind.upper()}",
                    family="subject-to-l24",
                    intervention="subject",
                    source=f"blocks.{layer}.hook_mlp_out",
                    source_position="subject",
                    receiver=f"blocks.24.attn.hook_{receiver_kind}",
                    receiver_position="subject",
                    receiver_head=6,
                    random_receiver_head=1,
                )
            )
    for layer in (0, 8, 16, 23):
        paths.append(
            PathSpec(
                name=f"resid{layer}(relation)->L24H26.Q",
                family="relation-to-l24",
                intervention="relation",
                source=f"blocks.{layer}.hook_resid_pre",
                source_position="relation",
                receiver="blocks.24.attn.hook_q",
                receiver_position="output",
                receiver_head=26,
                random_receiver_head=10,
            )
        )
    paths.extend(
        [
            PathSpec(
                name="L24H26(output)->L31H3.Q",
                family="l24-to-l31",
                intervention="subject",
                source="blocks.24.attn.hook_result",
                source_position="output",
                source_head=26,
                receiver="blocks.31.attn.hook_q",
                receiver_position="output",
                receiver_head=3,
                random_receiver_head=19,
            ),
            PathSpec(
                name="L24H26(subject)->L31H3.K",
                family="l24-to-l31",
                intervention="subject",
                source="blocks.24.attn.hook_result",
                source_position="subject",
                source_head=26,
                receiver="blocks.31.attn.hook_k",
                receiver_position="subject",
                receiver_head=0,
                random_receiver_head=4,
            ),
            PathSpec(
                name="L24H26(subject)->L31H3.V",
                family="l24-to-l31",
                intervention="subject",
                source="blocks.24.attn.hook_result",
                source_position="subject",
                source_head=26,
                receiver="blocks.31.attn.hook_v",
                receiver_position="subject",
                receiver_head=0,
                random_receiver_head=4,
            ),
            PathSpec(
                name="L24H26(relation)->L31H3.K",
                family="l24-to-l31",
                intervention="relation",
                source="blocks.24.attn.hook_result",
                source_position="relation",
                source_head=26,
                receiver="blocks.31.attn.hook_k",
                receiver_position="relation",
                receiver_head=0,
                random_receiver_head=4,
            ),
            PathSpec(
                name="L24H26(relation)->L31H3.V",
                family="l24-to-l31",
                intervention="relation",
                source="blocks.24.attn.hook_result",
                source_position="relation",
                source_head=26,
                receiver="blocks.31.attn.hook_v",
                receiver_position="relation",
                receiver_head=0,
                random_receiver_head=4,
            ),
            PathSpec(
                name="L24H26(output)->MLP29.in",
                family="attention-to-mlp",
                intervention="subject",
                source="blocks.24.attn.hook_result",
                source_position="output",
                source_head=26,
                receiver="blocks.29.hook_mlp_in",
                receiver_position="output",
                random_receiver="blocks.28.hook_mlp_in",
            ),
            PathSpec(
                name="L24H26(output)->MLP31.in",
                family="attention-to-mlp",
                intervention="subject",
                source="blocks.24.attn.hook_result",
                source_position="output",
                source_head=26,
                receiver="blocks.31.hook_mlp_in",
                receiver_position="output",
                random_receiver="blocks.30.hook_mlp_in",
            ),
            PathSpec(
                name="L31H3(output)->MLP31.in",
                family="attention-to-mlp",
                intervention="subject",
                source="blocks.31.attn.hook_result",
                source_position="output",
                source_head=3,
                receiver="blocks.31.hook_mlp_in",
                receiver_position="output",
            ),
        ]
    )
    return paths


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument(
        "--examples", type=Path, default=directory / "data/factorial_examples.jsonl"
    )
    parser.add_argument(
        "--output", type=Path, default=directory / "results/path_results.json"
    )
    parser.add_argument("--max-examples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--path-filter", default="")
    parser.add_argument("--templates", nargs="+", default=["lookup", "fact"])
    return parser.parse_args()


def load_examples(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def stratified_examples(
    examples: list[dict[str, Any]],
    intervention: str,
    template: str,
    maximum: int,
) -> list[dict[str, Any]]:
    groups = {
        relation: [
            example
            for example in examples
            if example["intervention"] == intervention
            and example["template"] == template
            and example["clean"]["relation"] == relation
        ]
        for relation in ("capital", "currency", "language")
    }
    per_relation = maximum // len(groups)
    selected = [
        example
        for relation_examples in groups.values()
        for example in relation_examples[:per_relation]
    ]
    leftovers = [
        example
        for relation_examples in groups.values()
        for example in relation_examples[per_relation:]
    ]
    return (selected + leftovers)[:maximum]


def position_tensor(
    examples: list[dict[str, Any]], side: str, position: Position, device: str
) -> torch.Tensor:
    if position == "output":
        return torch.full((len(examples),), -1, device=device, dtype=torch.long)
    key = f"{position}_position"
    return torch.tensor(
        [example[side][key] for example in examples], device=device
    )


def metric(
    logits: torch.Tensor, clean_ids: torch.Tensor, counterfactual_ids: torch.Tensor
) -> torch.Tensor:
    final = logits[:, -1, :]
    batch = torch.arange(final.shape[0], device=final.device)
    return final[batch, clean_ids] - final[batch, counterfactual_ids]


def patch_slice(
    value: torch.Tensor,
    donor: torch.Tensor,
    recipient_positions: torch.Tensor,
    donor_positions: torch.Tensor,
    head: int | None,
    donor_indices: torch.Tensor,
) -> torch.Tensor:
    patched = value.clone()
    batch = torch.arange(value.shape[0], device=value.device)
    source = donor.to(value.device)
    if head is None:
        patched[batch, recipient_positions, :] = source[
            donor_indices, donor_positions[donor_indices], :
        ]
    else:
        patched[batch, recipient_positions, head, :] = source[
            donor_indices, donor_positions[donor_indices], head, :
        ]
    return patched


def summarize(values: torch.Tensor) -> dict[str, Any]:
    array = values.detach().float().cpu().numpy()
    finite = array[np.isfinite(array)]
    if not len(finite):
        return {"n": 0, "mean": None, "median": None, "positive_fraction": None}
    return {
        "n": int(len(finite)),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "positive_fraction": float((finite > 0).mean()),
        "values": [float(value) for value in array],
    }


@torch.inference_mode()
def run_direction(
    model: HookedTransformer,
    spec: PathSpec,
    examples: list[dict[str, Any]],
    clean_tokens: torch.Tensor,
    counterfactual_tokens: torch.Tensor,
    clean_cache: Any,
    counterfactual_cache: Any,
    clean_values: torch.Tensor,
    counterfactual_values: torch.Tensor,
    clean_ids: torch.Tensor,
    counterfactual_ids: torch.Tensor,
    direction: Literal["restore", "corrupt"],
    control: Literal["path", "wrong_position", "shuffled", "receiver_node"],
) -> torch.Tensor:
    restoring = direction == "restore"
    recipient_side = "counterfactual" if restoring else "clean"
    donor_side = "clean" if restoring else "counterfactual"
    recipient_tokens = counterfactual_tokens if restoring else clean_tokens
    donor_cache = clean_cache if restoring else counterfactual_cache
    recipient_positions = position_tensor(
        examples, recipient_side, spec.source_position, str(recipient_tokens.device)
    )
    donor_positions = position_tensor(
        examples, donor_side, spec.source_position, str(recipient_tokens.device)
    )
    batch = torch.arange(len(examples), device=recipient_tokens.device)
    donor_indices = batch
    if control == "shuffled":
        donor_indices = torch.roll(batch, shifts=1)
    if control == "wrong_position":
        wrong_position: Position = (
            "relation" if spec.source_position in ("subject", "output") else "subject"
        )
        recipient_positions = position_tensor(
            examples, recipient_side, wrong_position, str(recipient_tokens.device)
        )
        donor_positions = position_tensor(
            examples, donor_side, wrong_position, str(recipient_tokens.device)
        )

    if control == "receiver_node":
        receiver_positions = position_tensor(
            examples, recipient_side, spec.receiver_position, str(recipient_tokens.device)
        )
        donor_receiver_positions = position_tensor(
            examples, donor_side, spec.receiver_position, str(recipient_tokens.device)
        )

        def patch_receiver_node(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            return patch_slice(
                value,
                donor_cache[spec.receiver],
                receiver_positions,
                donor_receiver_positions,
                spec.receiver_head,
                batch,
            )

        logits = model.run_with_hooks(
            recipient_tokens,
            return_type="logits",
            fwd_hooks=[(spec.receiver, patch_receiver_node)],
        )
    else:
        def patch_source(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            return patch_slice(
                value,
                donor_cache[spec.source],
                recipient_positions,
                donor_positions,
                spec.source_head,
                donor_indices,
            )

        with model.hooks(fwd_hooks=[(spec.source, patch_source)]):
            _, mediated_cache = model.run_with_cache(
                recipient_tokens,
                return_type=None,
                names_filter=lambda name: name == spec.receiver,
            )
        receiver_positions = position_tensor(
            examples, recipient_side, spec.receiver_position, str(recipient_tokens.device)
        )

        def patch_receiver(value: torch.Tensor, hook: Any) -> torch.Tensor:
            del hook
            return patch_slice(
                value,
                mediated_cache[spec.receiver],
                receiver_positions,
                receiver_positions,
                spec.receiver_head,
                batch,
            )

        logits = model.run_with_hooks(
            recipient_tokens,
            return_type="logits",
            fwd_hooks=[(spec.receiver, patch_receiver)],
        )

    values = metric(logits, clean_ids, counterfactual_ids)
    denominator = clean_values - counterfactual_values
    if restoring:
        return (values - counterfactual_values) / denominator
    return (clean_values - values) / denominator


@torch.inference_mode()
def run_node(
    model: HookedTransformer,
    spec: PathSpec,
    examples: list[dict[str, Any]],
    tokens: torch.Tensor,
    donor_cache: Any,
    clean_values: torch.Tensor,
    counterfactual_values: torch.Tensor,
    clean_ids: torch.Tensor,
    counterfactual_ids: torch.Tensor,
    direction: Literal["restore", "corrupt"],
) -> torch.Tensor:
    restoring = direction == "restore"
    recipient_side = "counterfactual" if restoring else "clean"
    donor_side = "clean" if restoring else "counterfactual"
    recipient_positions = position_tensor(
        examples, recipient_side, spec.source_position, str(tokens.device)
    )
    donor_positions = position_tensor(
        examples, donor_side, spec.source_position, str(tokens.device)
    )
    batch = torch.arange(len(examples), device=tokens.device)

    def patch_source(value: torch.Tensor, hook: Any) -> torch.Tensor:
        del hook
        return patch_slice(
            value,
            donor_cache[spec.source],
            recipient_positions,
            donor_positions,
            spec.source_head,
            batch,
        )

    logits = model.run_with_hooks(
        tokens, return_type="logits", fwd_hooks=[(spec.source, patch_source)]
    )
    values = metric(logits, clean_ids, counterfactual_ids)
    denominator = clean_values - counterfactual_values
    if restoring:
        return (values - counterfactual_values) / denominator
    return (clean_values - values) / denominator


@torch.inference_mode()
def run_spec(
    model: HookedTransformer, spec: PathSpec, examples: list[dict[str, Any]]
) -> dict[str, Any]:
    device = str(model.cfg.device)
    clean_tokens = torch.tensor(
        [example["clean"]["input_ids"] for example in examples], device=device
    )
    counterfactual_tokens = torch.tensor(
        [example["counterfactual"]["input_ids"] for example in examples], device=device
    )
    clean_ids = torch.tensor(
        [example["clean"]["answer_token_id"] for example in examples], device=device
    )
    counterfactual_ids = torch.tensor(
        [example["counterfactual"]["answer_token_id"] for example in examples],
        device=device,
    )
    names = {spec.source, spec.receiver}
    clean_logits, clean_cache = model.run_with_cache(
        clean_tokens, return_type="logits", names_filter=lambda name: name in names
    )
    counterfactual_logits, counterfactual_cache = model.run_with_cache(
        counterfactual_tokens,
        return_type="logits",
        names_filter=lambda name: name in names,
    )
    clean_values = metric(clean_logits, clean_ids, counterfactual_ids)
    counterfactual_values = metric(
        counterfactual_logits, clean_ids, counterfactual_ids
    )
    valid = (clean_values - counterfactual_values).abs() > 1e-3
    if not bool(valid.all()):
        raise ValueError(f"Near-zero denominator in {spec.name}")

    scores: dict[str, Any] = {}
    for direction in ("restore", "corrupt"):
        node_tokens = counterfactual_tokens if direction == "restore" else clean_tokens
        node_cache = clean_cache if direction == "restore" else counterfactual_cache
        scores[f"source_node_{direction}"] = summarize(
            run_node(
                model,
                spec,
                examples,
                node_tokens,
                node_cache,
                clean_values,
                counterfactual_values,
                clean_ids,
                counterfactual_ids,
                direction,
            )
        )
        for control in ("path", "wrong_position", "shuffled", "receiver_node"):
            scores[f"{control}_{direction}"] = summarize(
                run_direction(
                    model,
                    spec,
                    examples,
                    clean_tokens,
                    counterfactual_tokens,
                    clean_cache,
                    counterfactual_cache,
                    clean_values,
                    counterfactual_values,
                    clean_ids,
                    counterfactual_ids,
                    direction,
                    control,
                )
            )

    random_spec = None
    if spec.random_receiver_head is not None:
        random_spec = replace(spec, receiver_head=spec.random_receiver_head)
    elif spec.random_receiver is not None:
        random_spec = replace(spec, receiver=spec.random_receiver)
    if random_spec is not None:
        random_names = {spec.source, random_spec.receiver}
        _, random_clean_cache = model.run_with_cache(
            clean_tokens, return_type=None, names_filter=lambda name: name in random_names
        )
        _, random_counterfactual_cache = model.run_with_cache(
            counterfactual_tokens,
            return_type=None,
            names_filter=lambda name: name in random_names,
        )
        for direction in ("restore", "corrupt"):
            scores[f"random_path_{direction}"] = summarize(
                run_direction(
                    model,
                    random_spec,
                    examples,
                    clean_tokens,
                    counterfactual_tokens,
                    random_clean_cache,
                    random_counterfactual_cache,
                    clean_values,
                    counterfactual_values,
                    clean_ids,
                    counterfactual_ids,
                    direction,
                    "path",
                )
            )
    return {
        "spec": asdict(spec),
        "template": examples[0]["template"],
        "num_examples": len(examples),
        "example_ids": [example["example_id"] for example in examples],
        "baseline_denominator": summarize(clean_values - counterfactual_values),
        "scores": scores,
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
    model.set_use_hook_mlp_in(True)
    results = []
    for spec in path_specs():
        if args.path_filter and args.path_filter not in spec.name:
            continue
        for template in args.templates:
            selected = stratified_examples(
                examples, spec.intervention, template, args.max_examples
            )
            if not selected:
                continue
            print(f"{spec.name} [{template}] n={len(selected)}", flush=True)
            results.append(run_spec(model, spec, selected))
    output = {
        "model": args.model,
        "seed": args.seed,
        "max_examples_per_path_template": args.max_examples,
        "gqa_note": (
            "Qwen3-4B has 32 query heads and 8 KV heads; H26 uses KV group 6 "
            "and H3 uses KV group 0. K/V interventions therefore affect the "
            "four query heads sharing that KV group."
        ),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
