# SPDX-License-Identifier: Apache-2.0
"""Recognize plain GQA roles without opening weights or importing frontends."""
import math
import struct

FRONT = "f68cd9fffdbb8fa995ef0b912da33eeaafba004e"
MATS = ("q", "k", "v", "o", "gate", "up", "down")
GGUF_NAMES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
DENSE_KEYS = {
    "block_count", "embedding_length", "feed_forward_length", "context_length", "vocab_size",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.layer_norm_rms_epsilon", "rope.dimension_count", "rope.freq_base",
}
PLAIN_DEFAULTS = {
    "expert_count": (0,), "expert_used_count": (0,), "attention.scale": (0,),
    "embedding_scale": (0,), "residual_scale": (0,), "logit_scale": (0,),
    "use_parallel_residual": (False,), "rope.scaling.type": ("none", "linear"),
    "rope.scaling.factor": (0, 1), "rope.scale_linear": (0, 1),
    "rope.scaling.alpha": (0,), "rope.scaling.attn_factor": (1,),
    "rope.scaling.finetuned": (False,),
}


def need(condition, text):
    if not condition:
        raise ValueError(text)


def positive(value, name):
    need(type(value) is int and value > 0, f"expected uniform positive {name}")
    return value


def bits(value):
    need(type(value) in (int, float) and math.isfinite(value), "expected finite scalar")
    return struct.unpack("<I", struct.pack("<f", value))[0]


def rounded(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def role_tensor(tensors, name, shape, dtype, blocked, *, private):
    tensor = tensors.pop(name, None)
    value = {"tensor": name, "gguf_shape": list(shape), "dtype": dtype}
    if tensor is None:
        blocked.add(f"missing_tensor:{name}")
        return value
    if tensor.dims != shape or tensor.dtype != dtype:
        blocked.add(f"tensor_role_mismatch:{name}")
    value.update(gguf_shape=list(tensor.dims), dtype=tensor.dtype, bytes=tensor.size)
    if private:
        value["file_offset"] = tensor.offset
    return value


def describe(header, version, *, private=False):
    meta = header.fields
    family = meta.get("general.architecture")
    if family != "llama":
        return {"architecture": family, "gguf_version": version, "frontend_commit": FRONT,
                "format": "little_endian_gguf", "blocked": ["not_llama_upstream_dispatch"]}
    llama = {key[6:]: val for key, val in meta.items() if key.startswith("llama.")}
    n = positive(llama["block_count"], "layer count")
    need(n <= 512, "layer count outside audit bounds")
    hidden = positive(llama["embedding_length"], "hidden width")
    ffn = positive(llama["feed_forward_length"], "FFN width")
    heads = positive(llama["attention.head_count"], "attention heads")
    kv_heads = positive(llama.get("attention.head_count_kv", heads), "KV heads")
    ctx = positive(llama["context_length"], "train context")
    need(hidden % heads == 0 and heads % kv_heads == 0, "nonintegral head partition")
    dk = positive(llama.get("attention.key_length", hidden // heads), "K head width")
    dv = positive(llama.get("attention.value_length", hidden // heads), "V head width")
    rot = positive(llama.get("rope.dimension_count", dk), "RoPE dimensions")
    eps = llama["attention.layer_norm_rms_epsilon"]
    base = llama.get("rope.freq_base", 10000.0)
    need(0 < bits(eps) < 0x7f800000 and base > 1, "invalid model norm/RoPE scalar")
    vocab_meta = meta.get("tokenizer.ggml.tokens", {})
    need(isinstance(vocab_meta, dict) and vocab_meta.get("type") == 8, "model vocabulary descriptor")
    vocab = positive(vocab_meta.get("count"), "vocabulary size")
    need(llama.get("vocab_size", vocab) == vocab, "declared vocabulary count differs")
    blocked = set()
    if meta.get("general.file_type") != 2:
        blocked.add("not_q4_0_file_type")
    if dk != dv or dk != rot or heads * dk != hidden:
        blocked.add("not_full_adjacent_head_rotation")
    for key, value in llama.items():
        if key in DENSE_KEYS:
            continue
        if key == "rope.scaling.original_context_length" and value == ctx:
            continue
        if key not in PLAIN_DEFAULTS:
            blocked.add(f"unclassified_llama_metadata:{key}")
        elif not any(value == neutral and (type(value) is type(neutral) or
                     type(value) in (int, float) and type(neutral) in (int, float))
                     for neutral in PLAIN_DEFAULTS[key]):
            blocked.add(f"non_plain_llama_metadata:{key}")
    scale_value = rounded(1.0 / rounded(math.sqrt(dk)))
    all_tensors = {t.name: t for t in header.tensors}
    shapes = ((hidden, heads * dk), (hidden, kv_heads * dk), (hidden, kv_heads * dv),
              (heads * dk, hidden), (hidden, ffn), (hidden, ffn), (ffn, hidden))
    layers = []
    for layer in range(n):
        prefix = f"blk.{layer}."
        mats = {role: role_tensor(all_tensors, prefix + name + ".weight", shape, "Q4_0", blocked, private=private)
                for role, name, shape in zip(MATS, GGUF_NAMES, shapes, strict=True)}
        norms = {role: role_tensor(all_tensors, prefix + role + "_norm.weight", (hidden,), "F32",
                                   blocked, private=private)
                 for role in ("attn", "ffn")}
        layers.append({"layer": layer, "matrices": mats, "norms": norms})
    outside = {name: role_tensor(all_tensors, name, shape, dtype, blocked, private=private)
               for name, shape, dtype in (("token_embd.weight", (hidden, vocab), "Q4_0"),
                                          ("output_norm.weight", (hidden,), "F32"),
                                          ("output.weight", (hidden, vocab), "Q6_K"))}
    for name in all_tensors:
        blocked.add(f"unexpected_tensor:{name}")
    graph = {"class": "llama_model_llama", "builder": "graph<false>", "activation": "SiLU parallel gate/up",
             "norm": "RMS then multiply", "rope_mode": 0, "rope_freq_base_bits": bits(base),
             "rope_freq_base_defaulted": "rope.freq_base" not in llama, "rope_freq_scale_bits": bits(1.0),
             "rope_attn_factor_bits": bits(1.0), "rope_ext_factor_bits": 0,
             "rms_epsilon_bits": bits(eps), "default_qk_scale_bits": bits(scale_value),
             "attn_residual_scale_bits": None, "ffn_residual_scale_bits": None,
             "tail_selection": "final layer after attention output projection before residual and FFN",
             "semantics": "fixed frontend plain-graph target; runtime settings still require validation"}
    result = {"architecture": family, "frontend_commit": FRONT, "gguf_version": version,
              "format": "little_endian_gguf", "file_type": meta.get("general.file_type"),
              "layers": n, "hidden": hidden, "ffn": ffn, "heads": heads, "kv_heads": kv_heads,
              "d_k": dk, "d_v": dv, "rope_dimensions": rot, "vocab": vocab, "train_context": ctx,
              "graph": graph, "matrix_role_order": list(MATS), "norm_role_order": ["attn", "ffn"],
              "matching_q4_projection_roles": sum(
                  entry.get("bytes", 0) > 0 and entry["dtype"] == "Q4_0" and tuple(entry["gguf_shape"]) == wanted
                  for layer in layers for entry, wanted in zip(layer["matrices"].values(), shapes, strict=True)),
              "matching_f32_norm_roles": sum(
                  entry.get("bytes", 0) > 0 and entry["dtype"] == "F32" and entry["gguf_shape"] == [hidden]
                  for layer in layers for entry in layer["norms"].values()),
              "layer_roles": layers, "outside_block": outside, "blocked": sorted(blocked)}
    if private:
        result["header_sha256"] = header.header_sha256
        result["header_bytes"] = header.data
        result["file_bytes"] = header.total
    return result
