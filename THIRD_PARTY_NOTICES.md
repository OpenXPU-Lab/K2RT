# Third-party notices

These notices accompany the K2RT source distribution. The licenses listed below apply to their identified components. Keep the corresponding license files and notices with copies of those components.

## ggml and the OpenXPU-Lab KL1 SIMD adaptation

`tensor/simd/add.xpu` and `tensor/simd/ggml-k200-f32-bits.h` carry the MIT license. The source headers credit the OpenXPU-Lab contributors and identify portions derived from llama.cpp and ggml. Copyright (c) 2023–2026 The ggml authors and Copyright (c) 2026 OpenXPU-Lab contributors. The complete MIT notice is provided with this component. [MIT license](tensor/simd/LICENSE) · [Component provenance](tensor/simd/README.md) · [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp)

## ONNX MatMulInteger test fixture

`tensor/onnx/` contains the ONNX 1.19.1 `test_matmulinteger` model, five TensorProto inputs and outputs, and `fixture.h` generated from those test tensors. The extraction recipe pins the upstream distribution and independently checks the expected integer output. Copyright (c) ONNX Project Contributors. The fixture retains its Apache License, Version 2.0. [Upstream attribution](https://github.com/onnx/onnx/blob/v1.19.1/REUSE.toml) [Upstream fixture](https://github.com/onnx/onnx/tree/v1.19.1/onnx/backend/test/data/node/test_matmulinteger) · [Apache license](tensor/onnx/LICENSE) · [Extraction recipe](tensor/extract_onnx.py)

## TensorFlow Lite Micro Hello World model

`examples/third_party/hello_world_int8.tflite` is the upstream TensorFlow Lite Micro INT8 sine regression model from commit `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1`. K2RT generates `sine_data.h` from the model by transposing weights, folding the input zero-point correction into bias, and precomputing fixed-point multipliers. The original TensorFlow Lite Micro example is by The TensorFlow Authors. The model and derived fixture retain the Apache License, Version 2.0. [Pinned upstream model](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/examples/hello_world/models/hello_world_int8.tflite) · [Apache license](examples/third_party/LICENSE) · [Changes and provenance](examples/third_party/README.md)

## UCI Optical Recognition of Handwritten Digits

The source dataset is *Optical Recognition of Handwritten Digits* by E. Alpaydin and C. Kaynak, distributed via the UCI Machine Learning Repository under Creative Commons Attribution 4.0 International. K2RT repackaged eight selected test examples as little-endian fixtures and generated the associated classifier weights and reference values. The distribution preserves the dataset attribution and identifies these project changes. [Dataset and citation](https://doi.org/10.24432/C50P49) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [Fixture details](examples/digits/README.md)

## External dependencies and research fixtures

The Kunlun SDK, compiler toolchain, device CRT, drivers, firmware and vendor libraries are supplied by the user under their applicable terms. K2RT source recipes can build or link against them. Review the licenses and notices of the actual components before distributing resulting binaries or device images. [K2RT build inputs](tools/kl1/README.md)

IREE, flatcc and torchtune are optional external dependencies used by particular build or validation recipes. Use the relevant upstream license and notice inventory when packaging a resulting artifact that includes their material. [IREE v3.12.0](https://github.com/iree-org/iree/tree/v3.12.0) · [Pinned flatcc](https://github.com/dvidelabs/flatcc/tree/9362cd00f0007d8cbee7bff86e90fb4b6b227ff3) · [torchtune v0.6.1](https://github.com/pytorch/torchtune/tree/v0.6.1)

The Qwen `q_proj` examples refer to precise upstream checkpoint revisions and fixture ranges. Obtain any needed model assets under the terms of the specific model repository. The MiniCPM replay references project-external captures from a MiniCPM5-2B configuration. The model references identify provenance. [Qwen2.5 quantized checkpoint](https://huggingface.co/RedHatAI/Qwen2.5-7B-Instruct-quantized.w8a8/tree/ef9e1cca359fbad39c343f337023317444a5fe8a) · [Qwen3 quantized checkpoint](https://huggingface.co/ishita-codes-ai/Qwen3-1.7B-W8A8-INT8/tree/d05640e680ca0f0f0acdc3564cf998e8c15cc466) · [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B)

The [whole-graph examples](examples/networks12/README.md) use the same UCI dataset. Their scripts train and quantize three networks, derive row and patch features, and produce local reference logits. The source archive excludes the original dataset, trained weight files and per-image outputs. It includes aggregate measurements, timing samples and verification hashes.

## Dataflow and communication design references

The [dataflow review](docs/research/dataflow.md) identifies the pinned kunlunK200_lib and KunlunK200 designs, upstream licenses, and FlashAttention references. The [transport review](docs/research/transport.md) links the external resource-lifetime and completion examples. The packed projection, image review and request code are K2RT implementations. These additions ship no upstream SDK archive, driver, linked device image or captured model weights.

## Application inputs and external packing code

The [ResNet-50 example](examples/vision13/README.md) uses the Torchvision API, operator-supplied ImageNet1K V2 weights and test photos. The Torchvision software license and the terms for pretrained weights and input images apply separately. [Torchvision model guidance](https://github.com/pytorch/vision/blob/main/docs/source/models.rst). The diffusion example requires a separately licensed SD1.5 checkpoint, historical archives and tokenizer. [Model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [Reproduction requirements](docs/research/sd15-full13.md). No weights, original photos, tokenizer, generated images or historical archives are bundled here.

The [Q4 bridge](docs/research/math-reuse13.md) links the original user-supplied MIT-licensed kunlunK200_lib host packer. Preserve its [upstream copyright and MIT notice](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/LICENSE) with compiled copies. The bridge sources in this repository do not include the upstream distribution.

## External device providers and driver input

The [Q4 programs](docs/research/q414.md) and [FlashAttention programs](docs/research/flash14.md) use separate pinned revisions of kunlunK200_lib. Preserve the upstream MIT copyright and permission notice with any external builds of [Q4](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/LICENSE) and [FlashAttention](https://github.com/UnagiDojyou/kunlunK200_lib/blob/bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc/LICENSE). The K2RT host adapters expect operator-supplied device images. The [serving comparison](docs/research/vllm14.md) requires an independent installation of vLLM, the external offload plugin, model and cache.

The [SSE driver delta](docs/research/sse14.md) works on a separately authorized local archive. It preserves the existing source notices. The input archive and private generated file include third-party driver code and SDK headers with separate terms. Neither archive is part of this distribution.

## Q4_0 gated MLP

The [ACT37 encoder](tensor/kl1_hpc_w13_act37/LICENSE.upstream) and [1D N64 wrapper](tensor/kl1_hpc_mlp32/oned.xpu) derive from the MIT-licensed UnagiDojyou/kunlunK200_lib revision 6c71021078922324176dfb38540399474d442a65. Retain the [original MIT license](tensor/kl1_hpc_mlp32/LICENSE.upstream) and [upstream notices](tensor/kl1_hpc_mlp32/THIRD_PARTY.upstream.md). The [component inventory](tensor/kl1_hpc_mlp32/UPSTREAM.md) distinguishes original kernels, modifications and K2RT code. SDK headers, libraries and compiled loader images are external.
## GGUF inference adapter

[kunlunK200_llama.cpp](https://github.com/UnagiDojyou/kunlunK200_llama.cpp/tree/cbd37dcec33bcaf7c16b3ad35c51fa83baa903a2) and [kunlunK200_lib](https://github.com/UnagiDojyou/kunlunK200_lib/tree/6c71021078922324176dfb38540399474d442a65) are external MIT-licensed projects. The source overlay in examples/gguf38 includes matched fragments for those versions. See the [ggml authors' license](examples/gguf38/LICENSE-llama.cpp) and [Deelon's license](examples/gguf38/LICENSE-kunlunK200). Preserve the upstream notices when building or redistributing derivatives. No model, vendor SDK or compiled accelerator image is included here. Model weights and the SDK have their own terms.
