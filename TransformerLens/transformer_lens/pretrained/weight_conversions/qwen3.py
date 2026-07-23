from typing import Any

import einops
import torch

from transformer_lens.HookedTransformerConfig import HookedTransformerConfig


def convert_qwen3_weights(qwen: Any, cfg: HookedTransformerConfig):
    """Convert Hugging Face Qwen3 weights to TransformerLens format."""
    state_dict = {}

    state_dict["embed.W_E"] = qwen.model.embed_tokens.weight

    if cfg.n_key_value_heads is None:
        gqa_prefix = ""
        n_kv_heads = cfg.n_heads
    else:
        gqa_prefix = "_"
        n_kv_heads = cfg.n_key_value_heads

    assert cfg.d_mlp is not None

    for layer in range(cfg.n_layers):
        hf_layer = qwen.model.layers[layer]
        prefix = f"blocks.{layer}"

        state_dict[f"{prefix}.ln1.w"] = hf_layer.input_layernorm.weight

        state_dict[f"{prefix}.attn.W_Q"] = einops.rearrange(
            hf_layer.self_attn.q_proj.weight,
            "(n h) m -> n m h",
            n=cfg.n_heads,
        )
        state_dict[f"{prefix}.attn.{gqa_prefix}W_K"] = einops.rearrange(
            hf_layer.self_attn.k_proj.weight,
            "(n h) m -> n m h",
            n=n_kv_heads,
        )
        state_dict[f"{prefix}.attn.{gqa_prefix}W_V"] = einops.rearrange(
            hf_layer.self_attn.v_proj.weight,
            "(n h) m -> n m h",
            n=n_kv_heads,
        )

        state_dict[f"{prefix}.attn.q_norm.w"] = hf_layer.self_attn.q_norm.weight
        state_dict[f"{prefix}.attn.k_norm.w"] = hf_layer.self_attn.k_norm.weight

        state_dict[f"{prefix}.attn.b_Q"] = torch.zeros(
            cfg.n_heads, cfg.d_head, dtype=cfg.dtype
        )
        state_dict[f"{prefix}.attn.{gqa_prefix}b_K"] = torch.zeros(
            n_kv_heads, cfg.d_head, dtype=cfg.dtype
        )
        state_dict[f"{prefix}.attn.{gqa_prefix}b_V"] = torch.zeros(
            n_kv_heads, cfg.d_head, dtype=cfg.dtype
        )

        state_dict[f"{prefix}.attn.W_O"] = einops.rearrange(
            hf_layer.self_attn.o_proj.weight,
            "m (n h) -> n h m",
            n=cfg.n_heads,
        )
        state_dict[f"{prefix}.attn.b_O"] = torch.zeros(cfg.d_model, dtype=cfg.dtype)

        state_dict[f"{prefix}.ln2.w"] = hf_layer.post_attention_layernorm.weight
        state_dict[f"{prefix}.mlp.W_in"] = hf_layer.mlp.up_proj.weight.T
        state_dict[f"{prefix}.mlp.W_gate"] = hf_layer.mlp.gate_proj.weight.T
        state_dict[f"{prefix}.mlp.b_in"] = torch.zeros(cfg.d_mlp, dtype=cfg.dtype)
        state_dict[f"{prefix}.mlp.W_out"] = hf_layer.mlp.down_proj.weight.T
        state_dict[f"{prefix}.mlp.b_out"] = torch.zeros(cfg.d_model, dtype=cfg.dtype)

    state_dict["ln_final.w"] = qwen.model.norm.weight
    state_dict["unembed.W_U"] = qwen.lm_head.weight.T
    state_dict["unembed.b_U"] = torch.zeros(cfg.d_vocab, dtype=cfg.dtype)

    return state_dict
