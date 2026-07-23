"""Check that the converted TransformerLens model matches Hugging Face logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from transformer_lens import HookedTransformer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/Qwen3-4B")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    input_ids = tokenizer(args.prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()

    with torch.inference_mode():
        hf_logits = hf_model(input_ids).logits.float()

    tl_model = HookedTransformer.from_pretrained(
        args.model,
        hf_model=hf_model,
        tokenizer=tokenizer,
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
        fold_value_biases=False,
        default_prepend_bos=False,
        dtype=torch.bfloat16,
        device="cuda",
    ).eval()
    with torch.inference_mode():
        tl_logits = tl_model(input_ids, return_type="logits").float()

    difference = hf_logits - tl_logits
    hf_top = int(hf_logits[0, -1].argmax())
    tl_top = int(tl_logits[0, -1].argmax())
    result = {
        "model": args.model,
        "prompt": args.prompt,
        "hf_top_token_id": hf_top,
        "tl_top_token_id": tl_top,
        "hf_top_token": tokenizer.decode([hf_top]),
        "tl_top_token": tokenizer.decode([tl_top]),
        "max_absolute_logit_difference": float(difference.abs().max()),
        "mean_absolute_logit_difference": float(difference.abs().mean()),
        "final_token_cosine_similarity": float(
            torch.nn.functional.cosine_similarity(hf_logits[0, -1], tl_logits[0, -1], dim=0)
        ),
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    if hf_top != tl_top or result["final_token_cosine_similarity"] < 0.999:
        raise RuntimeError("Qwen3 conversion did not match Hugging Face closely enough")


if __name__ == "__main__":
    main()
