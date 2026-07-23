"""Build matched country-capital pairs that Qwen3-4B answers correctly."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT_TEMPLATE = "The capital of {country} is"


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument("--input", type=Path, default=directory / "country_capitals.csv")
    parser.add_argument("--output-dir", type=Path, default=directory / "data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def one_token(tokenizer: Any, text: str) -> int | None:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return token_ids[0] if len(token_ids) == 1 else None


def locate_subject(prompt_ids: list[int], subject_id: int) -> int:
    positions = [index for index, token_id in enumerate(prompt_ids) if token_id == subject_id]
    if len(positions) != 1:
        raise ValueError(f"Expected one subject token {subject_id}, found positions {positions}")
    return positions[0]


def load_candidates(path: Path, tokenizer: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            country = row["country"]
            capital = row["capital"]
            subject_id = one_token(tokenizer, f" {country}")
            answer_id = one_token(tokenizer, f" {capital}")
            if subject_id is None or answer_id is None:
                rejected.append(
                    {
                        **row,
                        "status": "rejected_tokenization",
                        "country_tokens": tokenizer.tokenize(f" {country}"),
                        "capital_tokens": tokenizer.tokenize(f" {capital}"),
                    }
                )
                continue

            prompt = PROMPT_TEMPLATE.format(country=country)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            candidates.append(
                {
                    "country": country,
                    "capital": capital,
                    "prompt": prompt,
                    "input_ids": prompt_ids,
                    "subject_position": locate_subject(prompt_ids, subject_id),
                    "subject_token_id": subject_id,
                    "answer_token_id": answer_id,
                }
            )
    return candidates, rejected


@torch.inference_mode()
def screen_candidates(
    model: Any,
    tokenizer: Any,
    candidates: list[dict[str, Any]],
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, torch.Tensor]]:
    retained: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    logits_by_country: dict[str, torch.Tensor] = {}

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        encoded = tokenizer(
            [item["prompt"] for item in batch],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        outputs = model(**encoded).logits
        final_positions = encoded.attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(len(batch), device=model.device)
        final_logits = outputs[batch_indices, final_positions].float().cpu()

        for item, logits in zip(batch, final_logits):
            prediction_id = int(logits.argmax())
            prediction = tokenizer.decode([prediction_id])
            result = {
                **item,
                "prediction_token_id": prediction_id,
                "prediction": prediction,
                "answer_logit": float(logits[item["answer_token_id"]]),
            }
            if prediction_id == item["answer_token_id"]:
                result["status"] = "retained"
                retained.append(result)
                logits_by_country[item["country"]] = logits
            else:
                result["status"] = "rejected_incorrect_prediction"
                rejected.append(result)

    return retained, rejected, logits_by_country


def make_pairs(
    retained: list[dict[str, Any]],
    logits_by_country: dict[str, torch.Tensor],
    seed: int,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for item in retained:
        key = (len(item["input_ids"]), item["subject_position"])
        groups.setdefault(key, []).append(item)

    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    pair_index = 0
    for key, items in sorted(groups.items()):
        if len(items) < 2:
            continue
        rng.shuffle(items)
        counterfactuals = items[1:] + items[:1]
        for clean, counterfactual in zip(items, counterfactuals):
            clean_logits = logits_by_country[clean["country"]]
            counterfactual_logits = logits_by_country[counterfactual["country"]]
            clean_answer = clean["answer_token_id"]
            counterfactual_answer = counterfactual["answer_token_id"]
            pairs.append(
                {
                    "pair_id": pair_index,
                    "metric": "logit(clean_capital) - logit(counterfactual_capital)",
                    "clean": clean,
                    "counterfactual": counterfactual,
                    "clean_metric": float(
                        clean_logits[clean_answer] - clean_logits[counterfactual_answer]
                    ),
                    "counterfactual_metric": float(
                        counterfactual_logits[clean_answer]
                        - counterfactual_logits[counterfactual_answer]
                    ),
                }
            )
            pair_index += 1
    return pairs


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()

    candidates, tokenization_rejections = load_candidates(args.input, tokenizer)
    retained, prediction_rejections, logits_by_country = screen_candidates(
        model, tokenizer, candidates, args.batch_size
    )
    pairs = make_pairs(retained, logits_by_country, args.seed)

    write_jsonl(args.output_dir / "retained_examples.jsonl", retained)
    write_jsonl(
        args.output_dir / "rejected_examples.jsonl",
        tokenization_rejections + prediction_rejections,
    )
    write_jsonl(args.output_dir / "matched_pairs.jsonl", pairs)

    summary = {
        "model": args.model,
        "prompt_template": PROMPT_TEMPLATE,
        "source_rows": len(candidates) + len(tokenization_rejections),
        "single_token_country_and_capital": len(candidates),
        "correctly_predicted": len(retained),
        "matched_pairs": len(pairs),
        "seed": args.seed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
