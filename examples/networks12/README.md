# Small quantized Optdigits networks

`transformer1` and `transformer2` use eight input tokens, 32 channels and one 32-wide attention head. Each encoder block has pre-RMSNorm, Q/K/V, noncausal self-attention, an output projection, a residual, and a 32→64→32 feed-forward network with ReLU and a second residual. The classifier scores every token. Token zero supplies the ten classification scores. Each token contains an image row and its position features.

`vision` uses a shared 4×4 image projection at 16 spatial positions, followed by a 1×1 projection with 32 output channels and a 1×1 classifier. The input representation contains the zero-padded 4×4 patch and its position features. A four-stage binary sum reduces the class scores over the spatial grid. Both networks start at logical FP32 input rows supplied by the documented image transform.

The generator uses the pinned Optdigits archive with 3,823 official training images and 1,797 official test images. Training and activation-scale calibration use the training split. The evaluation uses all test images in their official order. Use Python with NumPy, then run the following from the repository root with the caller's copy of the archive.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m examples.networks12.train optdigits.zip bundles
OPENBLAS_NUM_THREADS=1 python -B -m examples.networks12.reference --dataset optdigits.zip \
    bundles/transformer1 bundles/transformer2 bundles/vision
```

Each `spec.json` binds the trained matrices, packed weights, full-test inputs, labels, and both FP32 and Q8 test logits. The leaf matrices are little-endian GGML Q8_0 in N-major order. Their FP16 block scales already contain the activation factor `2**shift`. The input encoder uses half-away rounding on `x / 2**shift`, and the matrix call uses unit activation scales in its weight packer. The full `test_x.f32` tensor has shape `[1797, rows, 32]`, and each expected logits file has shape `[1797, 10]`. `diag.bin` stores intermediate tensors for eight fixed test images. The diagnostic views identify byte offsets, shapes, and element types. The attention context uses a dense FP64 CPU calculation rounded to FP32. The RMS and ordered K32 products follow their specified FP32 and integer accumulation order.

## Device replay

Use [the UCI archive](https://doi.org/10.24432/C50P49) with its original filenames and bytes. The recorded training used NumPy 2.5.5. Numerical libraries can change the trained weights. Check the local hashes before claiming a matched reproduction. The on-device runner uses only the Python standard library.

1. Build the [Rust core and KL1 provider](../../backends/kl1/v04/README.md) with `K2RT_ENABLE_SDNN_BIND=1 K2RT_ENABLE_TIER9=1`. Retain the local provider digest, and obtain fresh grants from the machine's exclusive lease controller. The controller must hold the device locks, bind the actual device identity and generation, and verify both domains before and after each run.
2. Build the [compact matrix](../../tensor/kl1_flow9/README.md), [row and gather](../../tensor/kl1_rows12/README.md), and [attention](../../tensor/kl1_attention12/README.md) images using an authorized local toolchain. Run the linked checks on both builds for each argument tuple. Do this for every changed plan, including branches selected during calibration. For each launch from `graph.build(...).commands[:-1]`, `runtime.program.family(c.kernel)` gives its filename stem and `tuple(a for a in c.arguments if type(a) is int)` gives its scalar proof inputs. The production image directory contains the requested `compact.bin`, `rows.bin`, `gather.bin`, `strided.bin`, `attention.bin`, `qkv.bin`, `group.bin`, `group_rows.bin` or `group_codes.bin`. The [runtime pins](../../runtime/program.py) bind bytes to families. The caller supplies trusted compiler plans and shape-specific admission. A hash alone cannot establish safe launches.
3. Run each candidate in a fresh output directory. Set `PYTHONPATH` to the source root. The following command uses absolute paths supplied by the operator. Preserve `metrics.json`, `y.bin`, the environment identity and domain queue deltas. The runner checks every result against the quantized CPU oracle, including the replicated tail, and reads guards after timing.

```sh
export K2RT_V04_ENABLE_SDNN=1 K2RT_V04_RESIDENT_IMAGES=1 K2RT_V04_MIXED_ENGINES=1
python3 -B -m examples.networks12.run --native "$PROVIDER" --native-sha256 "$PROVIDER_SHA" \
  --grants "$GRANTS" --images "$IMAGES" --bundle "$BUNDLES/transformer2" \
  --pd both --policy twin --fused --grouped --attention rows --batch 4
```

Use `--policy paired` for the same two graphs on each primary stream, or `parallel` for one graph per domain. The vision graph uses `--batch 2` without attention options. It interleaves spatial input rows across images so every reduction pairs rows from the same image. Transformer batches use consecutive image rows and isolated attention segments. `--attention codes` enables the single-consumer rewrite. `--no-reuse`, `--memory shadow` and `--no-crop` are independent controls.

For local selection, run the candidates with `--limit 512` in the same device lease generation, then use `python3 -B -m examples.networks12.profile RUN1/metrics.json RUN2/metrics.json > profile.json`. Repeat the full run with `--profile profile.json --budget 150000` or a higher budget per domain. `--p95-ns` optionally filters measured wave latency. The selector uses trusted calibration for the same bundle, provider and grants. It compares warmed resident plans with measured packing, execution, transfer, completion and tail costs. It excludes compilation and opening. Retain the same allowed candidate set in the admission controller.

For the [mixed low-bit graph](../../docs/research/residual12.md), run `python3 -B -m examples.networks12.residual` with the same native, digest, grants and images options and `--m 16 --width 128 --rounds 96`. Repeat with `--shared` and its admitted `shared.bin`. The [independent job study](../../docs/research/networks12.md#independent-engine-experiment) additionally sets `K2RT_ENABLE_PAIR_STUDY=1` **at provider build time**. Run `examples.networks12.overlap` with the four provider options and `--pd 0 --n 4096 --rounds 12 --repeats 32` in that separate build. Its measurement entry is excluded from the default library.

## Check the public evidence without hardware

```sh
python3 -IB tools/replay_networks12.py --self-test
python3 -IB tools/replay_overlap12.py --self-test
python3 -IB tools/replay_residual12.py --self-test
python3 -IB tools/replay_latency12.py --self-test
```

Add `--bundles bundles` to the first command to verify the regenerated tensor hashes, labels and expected outputs. [Measurements and boundaries](../../docs/research/networks12.md)
