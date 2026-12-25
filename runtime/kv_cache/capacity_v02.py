"""Capacity and analytical lower bounds for the frozen model storage formats."""
from pathlib import Path
import json


def align(n,granule):
    return (n+granule-1)//granule*granule


def estimate(profile,tokens,codec,page_tokens=256):
    if type(tokens) is not int or tokens<1 or type(page_tokens) is not int or page_tokens<1:
        raise ValueError("positive token and page counts required")
    if codec not in ("f16","f32","q8_0"):
        raise ValueError("unsupported KV codec")
    h,d=profile["kv_heads"],profile["dim"]
    layers=profile["full_attention_layers"]
    if codec=="q8_0" and d%32:
        raise ValueError("Q8_0 block-aligned head dimension required")
    row = d // 32 * 34 if codec == "q8_0" else d * {"f16": 2, "f32": 4}[codec]
    slots=align(tokens,page_tokens)
    # The Bonsai fixture interleaves K/V per head; its source pads each joint row to 64.
    pair=align(2*row,64) if profile["layout"]=="bonsai_joint_pitch64" else 2*row
    useful=tokens*h*2*row*layers
    stored=slots*h*pair*layers
    table=layers*(align(slots//page_tokens*4,64)+128) if profile["layout"]=="bonsai_joint_pitch64" else 0
    weights=profile["weight_payload_bytes"]
    minimum=weights+stored+table+profile["recurrent_state_f32"]
    # One read of every transformer weight and LM head, plus a single embedding lookup.
    emb=profile["embedding_bytes"]
    decode_weight=weights if profile["tied_head"] else weights-emb+emb//profile["vocab"]
    attention_pairs=tokens*(tokens+1)//2
    return dict(tokens=tokens,codec=codec,supported_by_position_config=tokens<=profile["max_positions"],
                rounded_slots=slots,kv_payload_used_bytes=useful,kv_storage_with_padding_bytes=stored+table,
                kv_internal_slack_and_metadata_bytes=stored+table-useful,
                recurrent_state_bytes=profile["recurrent_state_f32"],weight_tensor_bytes=weights,
                weight_state_kv_bytes=minimum,attention_decode_kv_unique_bytes=useful,
                one_pass_decode_weight_bytes=decode_weight,
                attention_qk_pv_prefill_flops=4*attention_pairs*profile["query_heads"]*d*layers,
                proposed_fp32_score_tile_bytes=128*128*4,full_graph_peak_scratch_bytes=None,
                physical_hbm_bytes=None,observed_h2d_bytes=None,observed_cross_pd_bytes=None,
                scenario_decode_transfer_bytes_one_layer_cut_fp16=2*profile["hidden"],
                seconds_one_payload_at_0_785_GB_s=2*profile["hidden"]/785000000,
                optimistic_decode_memory_ms_at_285_GB_s=(decode_weight+useful)/285000000,
                measured_device_latency=None)


def report():
    source=json.loads(Path(__file__).with_name("model_profiles.json").read_bytes())
    return dict(units="binary K at 4096..131072; last point is decimal 200000. Decimal GB/s.",
                assumptions="One sequence, dense full-attention positions, ideal GQA read sharing, no caching of weights across decode. FLOPs only cover QK and PV. Tied table read once in LM head. Non-Bonsai page metadata excluded. The score tile is illustrative and not a measured peak. Link transfer accounts for one logical host-staged handoff at an effective end-to-end link rate.",
                models={name:dict(profile=p,rows=[estimate(p,n,fmt) for n in (4096,16384,32768,65536,131072,200000)
                                                  for fmt in ("f16","q8_0","f32")]) for name,p in source.items()})


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
