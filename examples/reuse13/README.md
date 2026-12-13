# Reuse the verified hybrid compute paths

[Community FlashAttention device-graph build and replay](FLASH14.md)

The first reusable compute entry is the historical vLLM W8A16 FC and gated MLP ABI. The existing K2RT adapter exports its seven host-facing functions and calls the K2RT W8A16 provider. A compatible CPU vLLM plugin can select the adapter using the existing shared-library option. K2RT owns the allocations and SDK context. The Python plugin keeps its existing batching, CPU attention, KV storage and sampling. This connection needs no copy of the historical provider source. [Adapter](../minicpm/vllm.cpp) · [Provider](../../tensor/xdnn/w8a16/session.cpp) · [ABI](../../include/k2rt_w8a16.h)

| Entry and source | Proven execution boundary | Buffer, precision and ownership | License and packaging |
| --- | --- | --- | --- |
| [Historical vLLM CPU 0.25.1 hybrid](https://github.com/OpenXPU-Lab/.github/blob/main/research/historical-evidence.md), K2RT [MiniCPM adapter](../minicpm/README.md) | W8A16 FC and complete SwiGLU chains on physical PD1 in the archived model workload. CPU retains orchestration, norm, RoPE, attention, KV and sampling. | Contiguous host FP16 `[M,K]` input and `[M,N]` output, immutable signed INT8 `[N,K]` rows, FP32 row absmax. The provider owns one device and one thread for the session. K2RT owns leases, scratch and waits. Keep legacy `devin`, `devout`, dual-context calls and weight replacement outside this adapter. | K2RT and vLLM-K200 source Apache-2.0. The external plugin's NOTICE covers its upstream vLLM and SGLang material. Supply SDK, checkpoint and quantization cache separately. |
| [Historical llama.cpp-k200](https://github.com/OpenXPU-Lab/.github/blob/main/research/historical-evidence.md), independent MIT backend | The released alpha's route audit placed 84 ADD and 85 MUL nodes on K200 and 379 MUL_MAT nodes on CPU. Use this GGUF route as a separate comparator with actual operator placement recorded. | The GGML plugin owns its allocations. Its Q8_0 data uses K32 block scales. Porting a projection requires format conversion, activation/rounding verification and a K2RT-owned submission. | MIT. Retain its notices if redistributing source. Build against the pinned upstream and separately supplied SDK. |
| [K2RT GGML v3 backend](../../frameworks/ggml/README.md) | Existing directly submitted subgraph and standard GGML mixed-scheduler entry. The archived GGML quantized-model fixture dequantizes on the host and ran with an SDK mock. | Contiguous FP32 GGML buffers at the boundary, temporary K2RT resident node results, no persistent weight cache across invocation. Use explicit sinks with direct graph assignment. | MIT upstream GGML and K2RT adapter source under the repository license. The real GGUF is caller-supplied. |
| [Ordinary PyTorch resident graph](../../frameworks/torch/resident.md) | The archived unchanged torchtune FeedForward checks three LINEARs, SiLU and multiply per forward for actual Qwen projection weights. This is a reusable FP32 submodule route. | FP32 Storage owns opaque tensor IDs on the extension's single owner queue. Views and tensor lifetimes stay in the published adapter. Treat accumulation behavior as specific to the SDK test. | External PyTorch and torchtune are caller-supplied. Preserve the pinned torchtune BSD-3 license when packaging its verbatim module. |
| [IREE HAL for the same static FFN](../../compiler/iree_platform/README.md) | Five HAL dispatches reuse the existing XDNN operations. Actual native and HAL outputs matched across six runs for the fixed Qwen submodule. | The external VMFB binds eight preallocated FP32 ranges through opaque K2RT tokens. The calling process and thread keep the resident tensor owner through all releases. | External IREE, flatcc and torchtune are pinned by the existing installer. Its license directory accompanies the linked package. |
| [ORT custom operation](../../frameworks/onnxruntime/card/README.md), [vLLM 0.30 scheduler bridge](../../frameworks/v03/README.md) | ORT runs supported `MatMulInteger` through its CPU EP's K2RT custom op. The vLLM 0.30 archive replay qualifies metadata and plan preflight with zero device submissions. | ORT uses bounded contiguous signed INT8 inputs and an INT32 result returned at the operator boundary. The vLLM bridge associates CPU block-table slots with dense K2RT KV positions. Neither requires import of physical addresses. | External ONNX Runtime uses MIT. External vLLM uses Apache-2.0. Use their pinned versions and corresponding notices. |

## Recompute the real-device record offline

Run the standard-library verifier from the source root. `ARCHIVE` is the parent directory of the original capture, two operator replay windows and two synchronized generation windows. The expected directory names and SHA-256 values are in `verify.py`. The verifier calls the existing capture, dispatch-volume, replay and batch auditors. It reads the private window summaries and capture index and prints only aggregate counts and the capture digest. Its inputs are recorded TSV, JSON and JSONL files. Model tensors, binaries, runtime configuration and raw prompts stay at the fixture site. The verifier performs no device operations.

```sh
python3 -B -m examples.reuse13.verify "$ARCHIVE"
```

The existing framework auditors also run without external Python packages. Provide the original outputs and, for IREE, the matched installation directory to verify its embedded VMFB and descriptor table.

```sh
python3 -B examples/torch_mlp/verify.py "$TORCH_RUN"
python3 -B compiler/iree_platform/replay.py "$IREE_RUN" sdk "$IREE_INSTALL"
```

The archived PyTorch run checked 28,672 FP32 outputs at maximum absolute error `9.06e-6` against its CPU reference. The IREE replay checked 172,032 FP32 values, with six native and HAL outputs matching bitwise and maximum absolute error `2.49e-4` against its PyTorch reference. These are fixed feed-forward submodule runs.

The operator replay compared 222 actual calls per library on physical PD1. Both libraries matched on all calls. The 75 original calls and their 75 repeats each matched all 10,861,568 FP16 output words against the capture. In the changed-batch experiment, both libraries produced the same output, while isolating the last row changed 398,899 FP16 words relative to the original batch. Keep the original M and batch neighbors when claiming numerical equivalence. Physical queue deltas were `[0,918]` for the control and `[0,1534]` for K2RT. Physical queue deltas serve as dispatch evidence for these runs.

The synchronized generation comparison reused the same 169 effective weight IDs and verified 27 choices, 108 identical generated token IDs and 3,300 ABI calls per library across six groups. Both traces represented 4,056 logical linear projections per provider. Physical queue deltas were `[0,21320]` for the control and `[0,33987]` for K2RT. This was a fixed-batch diagnostic with instrumentation. Use a separate uninstrumented window for request speed. The operator control was a source rebuild with provider digest `bb481d8b…`, and the K2RT replay provider was `51932739…`. [Serving and scope](../minicpm/README.md) · [Archived replay auditor](../minicpm/audit_replay.py) · [Batch auditor](../minicpm/audit_locked.py)

## Compile the existing adapter

Use the source root, a separately provisioned Linux SDK and a matching Rust toolchain. The existing build compiles the adapter and checks dynamic linkage. It can accept a separately verified K2RT Rust DSO as its third argument. The actual historical build digest and the newly generated build digest identify independent binary artifacts.

```sh
bash examples/minicpm/build.sh "$OUT" "$SDK"
```

On an admitted K200 window, the existing workflow checks the loaded DSO, real ABI dispatch, physical queue activity, output and retirement. The replay documentation explains the conditions for the existing fixture and the original model plugin. [Device and service procedure](../minicpm/README.md)

The K2RT provider supports a positive standalone FC batch up to 512 and a gated batch up to 64. Its validated matrix dimensions are multiples of 64. Keep signed INT8 codes in `[-127,127]` and finite nonnegative row absmax values. The archived implementations both used a global W8A16 FC followed by per-channel correction. The legacy standalone route applies correction on the host and the K2RT route applies it on the card. The fixed-batch receipts above establish the observed output equivalence.
