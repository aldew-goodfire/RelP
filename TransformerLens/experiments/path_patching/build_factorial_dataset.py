"""Build a two-template factorial country × relation dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


RELATIONS = ("capital", "currency", "language")
TEMPLATES = {
    "lookup": "{country} — {relation}:",
    "fact": "Fact: {country} — {relation}:",
}


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument(
        "--input", type=Path, default=directory / "country_relations.csv"
    )
    parser.add_argument("--output-dir", type=Path, default=directory / "data")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def token_position(
    tokenizer: Any, prompt: str, value: str, start: int
) -> tuple[int, int] | None:
    encoded = tokenizer(
        prompt,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    end = start + len(value)
    positions = [
        index
        for index, (token_start, token_end) in enumerate(encoded["offset_mapping"])
        if token_start < end and token_end > start
    ]
    if len(positions) != 1:
        return None
    return positions[0], encoded["input_ids"][positions[0]]


def make_candidates(path: Path, tokenizer: Any) -> list[dict[str, Any]]:
    candidates = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for template_name, template in TEMPLATES.items():
                for relation in RELATIONS:
                    prompt = template.format(country=row["country"], relation=relation)
                    country_start = prompt.index(row["country"])
                    relation_start = prompt.index(relation)
                    subject = token_position(
                        tokenizer, prompt, row["country"], country_start
                    )
                    relation_token = token_position(
                        tokenizer, prompt, relation, relation_start
                    )
                    expected_ids = tokenizer.encode(
                        f" {row[relation]}", add_special_tokens=False
                    )
                    candidates.append(
                        {
                            "country": row["country"],
                            "relation": relation,
                            "answer": row[relation],
                            "template": template_name,
                            "prompt": prompt,
                            "input_ids": tokenizer.encode(
                                prompt, add_special_tokens=False
                            ),
                            "subject_position": None if subject is None else subject[0],
                            "subject_token_id": None if subject is None else subject[1],
                            "relation_position": (
                                None if relation_token is None else relation_token[0]
                            ),
                            "relation_token_id": (
                                None if relation_token is None else relation_token[1]
                            ),
                            "expected_single_token": len(expected_ids) == 1,
                        }
                    )
    return candidates


@torch.inference_mode()
def screen(
    model: Any,
    tokenizer: Any,
    candidates: list[dict[str, Any]],
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    retained = []
    rejected = []
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        encoded = tokenizer(
            [item["prompt"] for item in batch],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        logits = model(**encoded).logits
        final_positions = encoded.attention_mask.sum(dim=1) - 1
        final_logits = logits[
            torch.arange(len(batch), device=model.device), final_positions
        ].float().cpu()
        for item, item_logits in zip(batch, final_logits):
            prediction_id = int(item_logits.argmax())
            prediction = tokenizer.decode([prediction_id]).strip()
            valid = (
                item["subject_position"] is not None
                and item["relation_position"] is not None
                and item["expected_single_token"]
                and prediction.casefold() == item["answer"].casefold()
            )
            result = {
                **item,
                "prediction": prediction,
                "answer_token_id": prediction_id,
                "answer_logit": float(item_logits[prediction_id]),
                "status": "retained" if valid else "rejected",
            }
            (retained if valid else rejected).append(result)
    return retained, rejected


def next_with_different_answer(
    countries: list[str],
    records: dict[tuple[str, str, str], dict[str, Any]],
    country_index: int,
    template: str,
    relation: str,
) -> str:
    clean = records[(countries[country_index], template, relation)]
    for offset in range(1, len(countries)):
        candidate = countries[(country_index + offset) % len(countries)]
        if records[(candidate, template, relation)]["answer_token_id"] != clean[
            "answer_token_id"
        ]:
            return candidate
    raise ValueError(f"No distinct answer for {template}/{relation}")


def build_examples(retained: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = {
        (item["country"], item["template"], item["relation"]): item
        for item in retained
    }
    examples = []
    for template in TEMPLATES:
        for relation in RELATIONS:
            countries = sorted(
                country
                for country, item_template, item_relation in records
                if item_template == template and item_relation == relation
            )
            for country_index, country in enumerate(countries):
                try:
                    other_country = next_with_different_answer(
                        countries, records, country_index, template, relation
                    )
                except ValueError:
                    continue
                examples.append(
                    {
                        "example_id": len(examples),
                        "intervention": "subject",
                        "template": template,
                        "clean": records[(country, template, relation)],
                        "counterfactual": records[(other_country, template, relation)],
                    }
                )

        countries = sorted(
            {
                country
                for country, item_template, _ in records
                if item_template == template
            }
        )
        for country in countries:
            available = [
                relation
                for relation in RELATIONS
                if (country, template, relation) in records
            ]
            if len(available) < 2:
                continue
            for relation_index, relation in enumerate(available):
                next_relation = available[(relation_index + 1) % len(available)]
                clean = records[(country, template, relation)]
                relation_counterfactual = records[(country, template, next_relation)]
                if clean["answer_token_id"] != relation_counterfactual["answer_token_id"]:
                    examples.append(
                        {
                            "example_id": len(examples),
                            "intervention": "relation",
                            "template": template,
                            "clean": clean,
                            "counterfactual": relation_counterfactual,
                        }
                    )

                combined_candidates = [
                    item
                    for (other_country, item_template, item_relation), item in records.items()
                    if other_country != country
                    and item_template == template
                    and item_relation == next_relation
                    and item["answer_token_id"] != clean["answer_token_id"]
                ]
                if combined_candidates:
                    examples.append(
                        {
                            "example_id": len(examples),
                            "intervention": "combined",
                            "template": template,
                            "clean": clean,
                            "counterfactual": combined_candidates[0],
                        }
                    )
    return examples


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

    candidates = make_candidates(args.input, tokenizer)
    retained, rejected = screen(
        model, tokenizer, candidates, args.batch_size
    )
    examples = build_examples(retained)
    eligible_countries = sorted(
        {
            item["country"]
            for item in retained
            if all(
                any(
                    other["country"] == item["country"]
                    and other["template"] == template
                    and other["relation"] == relation
                    for other in retained
                )
                for template in TEMPLATES
                for relation in RELATIONS
            )
        }
    )
    write_jsonl(args.output_dir / "retained_records.jsonl", retained)
    write_jsonl(args.output_dir / "rejected_records.jsonl", rejected)
    write_jsonl(args.output_dir / "factorial_examples.jsonl", examples)
    summary = {
        "model": args.model,
        "templates": TEMPLATES,
        "relations": RELATIONS,
        "source_countries": len(candidates) // (len(TEMPLATES) * len(RELATIONS)),
        "retained_records": len(retained),
        "eligible_countries_correct_on_all_six_prompts": len(eligible_countries),
        "eligible_countries": eligible_countries,
        "factorial_examples": len(examples),
        "examples_by_template_and_intervention": {
            f"{template}/{intervention}": sum(
                example["template"] == template
                and example["intervention"] == intervention
                for example in examples
            )
            for template in TEMPLATES
            for intervention in ("subject", "relation", "combined")
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
