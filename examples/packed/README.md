# Run the logical-card matrix path

## Recalculate the measurements on a CPU host

Use Python 3.10+ from the root of a source checkout. Only fixture generation and the optional vectorized weight packer use NumPy. The release measurements used NumPy 2.5.5 for generation. An independent run with 2.3.5 reproduced the same inputs.

```sh
python3 -IB tools/replay_resident10.py --self-test --table
python3 -IB tools/replay_requests10.py --self-test --table
python3 -IB tools/replay_applications10.py --self-test
python3 -IB tools/replay_transport10.py --self-test
python3 -B -m examples.packed.generate "$BUNDLES"
```

Set `BUNDLES` to a fresh output directory. The generator creates wide, q4, batch, branch, tiny, tail and wide32. For each, it stores two distinct signed activation tensors, packed GGML weights, a file manifest and logical FP32 reference hashes. The oracle uses integer dot products on original codes and explicit ordered FP32 operations, independent of the kernel's physical layout.

## Prepare the hardware worker

Use an isolated Linux worker with exclusive live grants for one physical K200. An external controller must own both domain locks, check service and driver health, match the SDK and grants, qualify each image and physical shape, and retain the lease on uncertain completion. The worker consumes the controller's JSON array of grants. Each grant carries integer `pd`, `ordinal`, `generation`, `pci` and `model` fields. Obtain these from the live installation. Keep machine identity and grant files local. See [provider ownership](../../backends/kl1/v04/RESIDENT.md) and [qualification](../../tensor/kl1_flow9/README.md).

Build the three variants in distinct output directories following the qualification guide. Set `PAD`, `F32`, `COMPACT` to their respective build roots. For wide under the default request policy, each active PD has the same M1/N2048/G64 tile. The image and one cluster's physical spans can be reviewed before admission. The proof replays all clusters. Its default addresses are synthetic.

```sh
python3 -IB tools/check_packed_image.py "$COMPACT" --scale-dtype f16 \
  --activation-layout compact --shape 1 2048 64 18 1
cargo build --release --offline --locked
K2RT_ENABLE_TIER9=1 K2RT_ENABLE_SDNN_BIND=1 sh backends/kl1/v04/build.sh \
  "$XRE_INCLUDE" "$XRE_ELF" target/release/libk2rt.so "$PROVIDER_DIR"
```

Use XRE headers and the full path to the matched `libxpurt.so` supplied by the SDK owner. The experiment used XRE 4.33.0. The controller supplies `PROVIDER_SHA` after matching independent builds, symbols and linkage. The device program has a separate SHA-256 pin. Supply a new output directory per process. From the checkout root in a controller-managed shell, run the following only inside the qualified window.

```sh
export K2RT_V04_ENABLE_SDNN=1 K2RT_V04_RESIDENT_IMAGES=1
export PYTHONPATH="$PWD"
export LD_LIBRARY_PATH="$PROVIDER_DIR:$(dirname "$XRE_ELF")"
cd "$EMPTY_RUN_DIR"
python3 -B -m examples.packed.requests --bundle "$BUNDLES/wide/plan.json" \
  --native "$PROVIDER_DIR/libk2rt-v04-native.so" --native-sha256 "$PROVIDER_SHA" \
  --grants "$GRANT_FILE" --image "$COMPACT/a/block.bin" \
  --extra-image "$PAD/a/block.bin" --extra-image "$F32/a/block.bin" \
  --select --layout compact --strategy auto --pack-inputs --samples 12
```

Use absolute paths for all environment variables above. Expect 48 launches per domain, an exact-output check after every request and one terminal wait per domain per request. Retain `metrics.json`, the two input result directories, queue deltas and the closing health snapshot. Remove `--pack-inputs` for a prepacked request. Use `--strategy single` or `stripe` to force a control. Recalculate and admit the physical shapes first. A single-domain wide control uses N4096. Select `--layout padded` for wide32.

For the resident throughput control use the padded FP16-scale image. Check it with `tools/check_packed_image.py` for the same shape, then in a **fresh** controller-owned process and output directory run

```sh
python3 -B -m examples.packed.bench --bundle "$BUNDLES/wide/plan.json" \
  --native "$PROVIDER_DIR/libk2rt-v04-native.so" --native-sha256 "$PROVIDER_SHA" \
  --grants "$GRANT_FILE" --image "$PAD/a/block.bin" --pd both --strategy auto \
  --repeats 8 --samples 6
```

Expect 96 launches per domain and 12 waits per domain. The harness checks guards and the final logical result for each activation. Use `--memory shadow` to preserve offsets in HBM or `--memory hbm` for separate HBM allocations. [Measurement boundaries and limitations](../../docs/research/packed.md)

## Framework integration

```python
from runtime.packed import PackedSession

# The controller supplies the qualified provider, exclusive grants and image bytes.
# X is row-major signed codes. Each projection is a GGML blob, logical N and mode.
with PackedSession.from_codes(provider, digest, grants, images, x, m, k,
                              projections, activation_scales=factors) as session:
    y = session.request(session.pack(next_x))
```

The mapping `images` can contain `f16`, `compact` and `f32` bytes. The compiler rejects unrepresentable FP16 scales when FP32 is unavailable. Changing quantization factors requires preparing a new weight plane. For in-process reuse keep the grant set, generation, owner thread and process lifetime consistent. The exposed C entry `k2rt_v04_graph_cycle` uses the provider's version 1.2 symbol group. It accepts already validated local streams with terminal waits and synchronous host I/O. Keep endpoints alive through return and discard partial results on failure.

## Check caller-owned inputs

```sh
python3 -B examples/packed/fixture.py --mode 16 --m 8 --n 10 --k 64 \
  --activations a.i8 --weights w.q8 --write-reference ref.f32
```

Pass `--check-output y.bin` in place of `--write-reference` to compare a logical result. The adapter accepts signed row-major activation bytes for A8 or A4. For FP32 input, select `--activation-format f32` and an explicit `--activation-scale`. Bias, integer requantization and application postprocessing are the caller's responsibility.
