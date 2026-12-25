"""Offline vLLM 0.30.0 source and nominal FP32 arithmetic cross-check."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import tarfile


ARCHIVE = "5f8f4e890c042ffa1c3e103f81c35e2d96f60a0a175ac43a4adbae7006bef62b"
STABLE = "csrc/libtorch_stable/"
INT8 = STABLE + "quantization/w8a8/"
SOURCES = {
    INT8 + "int8/scaled_quant.cu": (
        "e6fc36b6ddc925e40e0a7a84543dd29da456c19672e0daf28f8287d2e3645243",
        ("absmax / 127.f", "(absmax == 0.f) ? 0.f : 127.f / absmax",
         "cvt.rni.sat.s8.f32", "static_cast<float>(src) * inv_s")),
    INT8 + "cutlass/scaled_mm_entry.cu": (
        "4dc6a4e80cc34fb6b770031009feaad5c12b660e06d99f2e3e356f82e34a6110",
        ("cutlass_scaled_mm_sm89(c, a, b, a_scales, b_scales, bias)",)),
    INT8 + "cutlass/scaled_mm_c2x.cu": (
        "5c31648dc6d86fa1e7d8990d4a056965725dcb9562637315d7d5c03944e14673",
        ("cutlass_gemm_sm89_int8_dispatch<int8_t, cutlass::bfloat16_t",
         "bias->scalar_type() == out.scalar_type()", "a_scales.scalar_type()",
         "b_scales.scalar_type()", "ScalarType::Float")),
    INT8 + "cutlass/scaled_mm_c2x.cuh": (
        "f5097fa2e36c1cab483a7c487c06b66dff04e8c6d88a49273096de2d0ecd87ab",
        ("std::conditional<std::is_same_v<ElementAB, int8_t>, int32_t,",
         "cutlass::arch::OpMultiplyAddSaturate")),
    STABLE + "cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp": (
        "133084a8182e281060cd0aadddeaeb67d929063b7b642d50e10124f69f742cd4",
        ("Sm80EVT<Compute0, ScaleB, Accum>", "Sm80EVT<Compute1, ScaleA, EVTCompute0>",
         "cutlass::homogeneous_multiply_add, ElementD, float",
         "RowLoad<ElementD>", "cutlass::FloatRoundStyle::round_to_nearest")),
    "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_int8.py": (
        "a4806079457e068b0616b9c83f6883489e4c16a23c74225143af86278d00a0de",
        ("data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32)",)),
    "vllm/model_executor/kernels/linear/scaled_mm/cpu.py": (
        "2a09760b318654bb42cbc7a84860eb9a5f2f125f0e599aa586965fafaf264e09",
        ("check_cpu_sgl_kernel(N, K, dtype)", "ops.onednn_scaled_int8_quant",
         "layer.bias_fp32 if bias is not None else None")),
    "csrc/cpu/dnnl_kernels.cpp": (
        "9b1f309db601eb149a305487fcfe58311e0ded50332a9acdd238331c399b40a4",
        ("max_value.reduce_max() / 127.0f", "const cvt_vec_t inv_scale(1.0 / scale_val)",
         "elems_fp32 = elems_fp32.clamp(i8_min_vec, i8_max_vec)",
         "elems_fp32 = elems_fp32 + bias_vec_fp32")),
    "csrc/cpu/sgl-kernels/vec.h": (
        "4bcbf988ad6e2d9164743356906ebad11a8db4bee9ea21d89d4be1677d90c91b",
        ("float eps = 1e-7", "amax = std::max(amax, eps)", "const float inv_scale = 127 / amax",
         "_MM_FROUND_TO_NEAREST_INT", "_mm512_set1_epi32(128)")),
    "csrc/cpu/sgl-kernels/gemm_int8.cpp": (
        "4587a11a90b9a001f7f3c219788b79f54ca95ef99ec3215113ef57aeedc1e8ce",
        ("_mm512_sub_epi32(vc32, vcomp)", "_mm512_fmadd_ps(_mm512_mul_ps(vc[col], vd0), vd1, vbias)")),
}


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16(value):
    word = struct.unpack("<I", struct.pack("<f", value))[0]
    return (word + 0x7fff + ((word >> 16) & 1)) >> 16


def run(archive, models):
    checksum = sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    if checksum.hexdigest() != ARCHIVE:
        raise ValueError("upstream archive identity")
    files = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name.removeprefix("vllm-0.30.0/")
            if name not in SOURCES:
                continue
            blob = tar.extractfile(member).read()
            expected, needles = SOURCES[name]
            if name in files or sha256(blob).hexdigest() != expected or not all(
                needle.encode("ascii") in blob for needle in needles
            ):
                raise ValueError("inconsistent upstream source " + name)
            files[name] = expected
    if files.keys() != SOURCES.keys():
        raise ValueError("missing upstream source")

    # Both real-number evaluations are nominal IEEE FP32 source replays.
    peak, activation = 1.125, 0.5625
    scale = f32(peak / 127)
    before = round(activation / scale)
    after = round(f32(activation * f32(127 / peak)))
    if (before, after) != (63, 64):
        raise ValueError("quantization counterexample")
    accum, a, w = 16777217, 0.00055694580078125, 0.15625
    old_output = bf16(f32(float(accum) * a * w))
    cutlass = bf16(f32(f32(f32(accum) * w) * a))
    if (old_output, cutlass) != (0x44b7, 0x44b6):
        raise ValueError("epilogue counterexample")
    biases = {}
    for model in ("q3", "q25"):
        header, = (models / model).glob("*.header.json")
        fields = json.loads(header.read_bytes())
        biases[model] = fields.get("model.layers.0.self_attn.q_proj.bias")
    if biases["q3"] is not None or biases["q25"]["dtype"] != "BF16" or biases["q25"]["shape"] != [3584]:
        raise ValueError("unexpected Q-projection bias inventory")
    return dict(vllm="0.30.0", archive_sha256=ARCHIVE, source_files=files,
                precision="nominal source replay, no CUDA binary or GPU execution",
                quantization_case=dict(peak=peak,activation=activation,fp32_scale=scale,
                                       old_signed_byte=before,cutlass_signed_byte=after),
                epilogue_case=dict(i32=accum,x_scale=a,w_scale=w,old_bf16=hex(old_output),
                                   cutlass_bf16=hex(cutlass)),
                q_proj_bias=biases, q25_bias_values_used=False,
                zero_scale=dict(cuda=0.0,onednn="zero scale then reciprocal without explicit zero branch",
                                sgl=f32(f32(1e-7)/127)),
                epilogue_order=dict(cuda="I32 to FP32, W scale then A scale or FMA bias, output RNE",
                                    sgl="I32 compensation then FP32, A scale then W scale or FMA bias",
                                    onednn="weight-scaled FP32 result then A scale and separate bias add"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("model_rows", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.archive, args.model_rows), indent=2))
