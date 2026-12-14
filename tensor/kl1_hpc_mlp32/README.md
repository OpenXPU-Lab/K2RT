# Resident Q4_0 MLP, M=1, H=3584, I=18944

This research module emits K2RT v04 commands. It has no device controller, automatic price or implicit fallback. Run `python -B -m unittest tensor.kl1_hpc_mlp32.test_plan` from the repository root. The tests replay the timing pairs and check the ABI. They do not exercise a device.

## Scope

The measured graph uses rank=None. Pass the original design.json bytes to lower.plan with the physical PD, exact precision contract and hashes of the seven separately admitted loader images. The owner must keep the 24 disjoint, aligned allocations and seven registrations alive until the stream completes, handle pending work on failure, and verify the actual aperture and capacity. The returned object contains ordered command segments, whole guarded allocations and interior views. Integer ranks describe an experimental two-domain layout only. They have no concurrent benchmark. The transfer edges require explicit ordering across owners.

Input X and output Y are FP32. Use lossless N32-packed W and original binary16 S from Q4_0 blocks as in examples/reuse13/q414_adapter.py, with geometry checked separately. No dense device weight matrix is allocated. Use the same X peak and two global signed A8 planes for Gate and Up. Apply W13 split scaling, positive zero for a zero weight scale, and sum FP32 partials in K32 order. Run FP32 SiLU times Up, encode that entire vector and project Down. ACT37 allows 296 peak words rounded to 304 for K=18944. The Down entry issues two 1D activation transfers. The SiLU source is ../kl1_hpc_silu_f32. Never substitute the original smaller peak buffer or independently encode output shards.

## Evidence

Single-domain KL1 trials used the two synthetic seeds in synth.py. The precision checks compare intermediate and final buffers against an independent reference. The design holds offline input and expected output hashes. The timing ledger excludes the first validation pair on each PD. Both arms used the same 13 launches. From first host submission through the final wait, nine waits versus one gave 4.016715 to 3.720795 ms on PD0 and 4.002905 to 3.709297 ms on PD1. All eight paired trials favored the last wait only. Each domain ran separately. The 114,573,312 B compressed payload divided by elapsed time gives 30.79 and 30.89 GB/s. These rates exclude setup, upload and diagnostic readback. Physical bus bytes and device-only cycles were unavailable. The sampled peak was 137 MiB including three partial arrays and guards. No model quality or token rate follows from this test.

## External sources

ACT37 and oned.xpu use the MIT-licensed Deelon implementation at UnagiDojyou/kunlunK200_lib commit 6c71021078922324176dfb38540399474d442a65. See ../kl1_hpc_w13_act37/LICENSE.upstream. Build oned.xpu against that checkout's kernels/native-q4/pipeline.h and its original dependencies using the same external compilation procedure as the existing Q414 controls. N64 and Sum retain the upstream symbols. Keep upstream notices and separately review the terms for SDK headers and libraries. This directory contains no vendor binary or SDK headers.
