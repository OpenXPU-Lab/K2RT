# Unreleased

- Added opt-in resident K32 lowering across complete single-row projection graphs. [Full dual-domain comparison](docs/research/paired15.md)

- Added signed 4-bit K32 projection and constant relocation, device-side paired activation encoding, and two-block FlashAttention replay. [Storage comparison](docs/research/block15.md) · [Activation precision](examples/reuse13/flash15/RESIDUAL.md)
- Added optional Direct graph transfers and completion checks, W8A16 scale residency and worker shutdown. [Same-window transport](docs/research/direct15.md) · [vLLM service](docs/research/vllm15.md)

- Added opt-in three-row and diagonal INT8 matrix providers, mixed SDNN and CL replay, per-domain timing selection and guarded terminal readback. [Full-network comparison](docs/research/provider14.md)
- Integrated external Q4 and FlashAttention programs through typed image contracts. Added W53 image admission and online vLLM comparisons with bounded scratch reuse. [Evidence index](docs/research/performance.md)
- Recorded a temporary Direct SSE driver experiment. No driver, SDK, model weights or device binaries are distributed.

# K2RT v0.8.0-rc.1

This source candidate keeps the Rust owner and the public C ABI. It adds application-scale evidence and adapters for existing implementations on a K200.

- Join three unit-scale activation panels in a single matrix call. A resident six-output Transformer request took 628 ms versus 747 ms with identical FP32 output words. The explicit two-plane route changes the numerical contract. [Timings, HBM, precision and controls](docs/research/scale13.md)
- Run pretrained ResNet-50 and a two-request SD1.5 pipeline. Distinguish throughput, single-request latency and independent replicas. [Application boundaries](docs/research/scale13.md) · [Diffusion](docs/research/sd15-full13.md)
- Reuse the original community Q4 host packer with existing device kernels. Verify noncontiguous D32 attention up to 16,384 tokens. [Math reuse](docs/research/math-reuse13.md) · [Hardware matrix](docs/research/hardware.md)
- Compare EDMA and Direct with independent preparation and explicit completion checks. The installed driver is unchanged. [Communication](docs/research/sse13-overlap.md)

The release includes source, measurement files and offline verification. Device runs require authorized external SDKs, model assets and reviewed device images. [Installation](docs/install.md)
