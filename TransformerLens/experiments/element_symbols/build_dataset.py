"""Build matched element-symbol pairs that Qwen3-4B answers correctly."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT_TEMPLATE = "The chemical symbol for {subject} is"


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument("--input", type=Path, default=directory / "elements.csv")
    parser.add_argument("--output-dir", type=Path, default=directory / "data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def one_token(tokenizer: Any, text: str) -> int | None:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return token_ids[0] if len(token_ids) == 1 else None


def load_candidates(
    path: Path, tokenizer: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = []
    rejected = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            subject = row["element"]
            answer = row["symbol"]
            subject_id = one_token(tokenizer, f" {subject}")
            answer_id = one_token(tokenizer, f" {answer}")
            if subject_id is None or answer_id is None:
                rejected.append(
                    {
                        "subject": subject,
                        "answer": answer,
                        "status": "rejected_tokenization",
                        "subject_tokens": tokenizer.tokenize(f" {subject}"),
                        "answer_tokens": tokenizer.tokenize(f" {answer}"),
                    }
                )
                continue
            prompt = PROMPT_TEMPLATE.format(subject=subject)
            input_ids = tokenizer.encode(prompt, add_special_tokens=False)
            positions = [
                index for index, token_id in enumerate(input_ids) if token_id == subject_id
            ]
            if len(positions) != 1:
                rejected.append(
                    {
                        "subject": subject,
                        "answer": answer,
                        "status": "rejected_subject_position",
                    }
                )
                continue
            candidates.append(
                {
                    "subject": subject,
                    "answer": answer,
                    "prompt": prompt,
                    "input_ids": input_ids,
                    "subject_position": positions[0],
                    "subject_token_id": subject_id,
                    "answer_token_id": answer_id,
                }
            )
    return candidates, rejected


@torch.inference_mode()
def screen(
    model: Any,
    tokenizer: Any,
    candidates: list[dict[str, Any]],
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, torch.Tensor]]:
    retained = []
    rejected = []
    logits_by_subject = {}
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
        final_logits = outputs[
            torch.arange(len(batch), device=model.device), final_positions
        ].float().cpu()
        for item, logits in zip(batch, final_logits):
            prediction_id = int(logits.argmax())
            result = {
                **item,
                "prediction_token_id": prediction_id,
                "prediction": tokenizer.decode([prediction_id]),
                "answer_logit": float(logits[item["answer_token_id"]]),
            }
            if prediction_id == item["answer_token_id"]:
                result["status"] = "retained"
                retained.append(result)
                logits_by_subject[item["subject"]] = logits
            else:
                result["status"] = "rejected_incorrect_prediction"
                rejected.append(result)
    return retained, rejected, logits_by_subject


def make_pairs(
    retained: list[dict[str, Any]],
    logits_by_subject: dict[str, torch.Tensor],
    seed: int,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for item in retained:
        groups.setdefault((len(item["input_ids"]), item["subject_position"]), []).append(item)
    rng = random.Random(seed)
    pairs = []
    for items in groups.values():
        if len(items) < 2:
            continue
        rng.shuffle(items)
        for clean, counterfactual in zip(items, items[1:] + items[:1]):
            clean_logits = logits_by_subject[clean["subject"]]
            counterfactual_logits = logits_by_subject[counterfactual["subject"]]
            clean_answer = clean["answer_token_id"]
            counterfactual_answer = counterfactual["answer_token_id"]
            pairs.append(
                {
                    "pair_id": len(pairs),
                    "metric": "logit(clean symbol) - logit(counterfactual symbol)",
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
    return pairs


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    candidates, token_rejections = load_candidates(args.input, tokenizer)
    retained, prediction_rejections, logits = screen(
        model, tokenizer, candidates, args.batch_size
    )
    pairs = make_pairs(retained, logits, args.seed)
    write_jsonl(args.output_dir / "retained_examples.jsonl", retained)
    write_jsonl(
        args.output_dir / "rejected_examples.jsonl",
        token_rejections + prediction_rejections,
    )
    write_jsonl(args.output_dir / "matched_pairs.jsonl", pairs)
    summary = {
        "model": args.model,
        "relation": "chemical element -> symbol",
        "prompt_template": PROMPT_TEMPLATE,
        "source_rows": len(candidates) + len(token_rejections),
        "single_token_subject_and_answer": len(candidates),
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
