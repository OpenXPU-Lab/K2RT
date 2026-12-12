# Resident matrix dataflow on KL1

A chain consumes signed row codes. Each projection uses ordinary GGML Q8_0 or Q4_0 blocks in the fixture. The compiler packs weights and chooses a physical row partition. A second projection can consume the first projection's result without a host conversion. A terminal can have up to three additional readers with the same input bit width and K. The client sees a logical FP32 tensor or a tuple of tensors.

## Offline

From the source root, run the following with Python 3.10 or newer. The examples use the standard library. For the full classification workload obtain the [official Optdigits archive](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) and set `OPTDIGITS` to its path. The generator checks the archive and the frozen weights, then computes the complete test scores. [Attribution](../digits/README.md)

```sh
python3 -B -m examples.dataflow.fixtures "$BUNDLES" --dataset "$OPTDIGITS"
python3 -B -m examples.dataflow.fixtures "$BUNDLES" --verify
python3 -IB tools/replay_flow11.py --self-test --fixtures "$BUNDLES"
python3 -IB tools/compare_flow11.py --table
python3 -IB tools/replay_fanout11.py --self-test --table
python3 -IB tools/replay_reduce11.py --self-test --table
python3 -IB tools/replay_sse11.py --self-test
```

For a self-contained synthetic example use `--bundle mix-small` in the first two commands instead of supplying a dataset. Omit `--fixtures` when replaying a measurement archive without the complete fixture set. The replays check existing measurements. They do not open a device.

## Build, check and run

Follow the [provider and lease setup](../packed/README.md). Use XRE 4.33.0 with the matching headers, the locked Rust build and a native provider built with both SDNN binding and workspace support. A separate controller must verify the physical card, health, fresh grants, queues, service state and two independent builds. Run under exclusive leases and keep them across recovery if ownership is uncertain.

Build [compact SDNN](../../tensor/kl1_flow9/build_compact.sh), [shared-scale accumulation](../../tensor/kl1_reduce11/build.sh), and each [CL program](../../tensor/kl1_bridge11/README.md) in separate output directories. Use the same isolated SDK mounts as for the bridge. Set the shell variables below to absolute directories, each containing `a/` and `b/`. The check enumerates every physical launch the supplied set selects. It checks linked instructions and simulated transfer bounds. It cannot establish live mappings or permission to run on a card.

```sh
python3 -IB tools/check_dataflow.py "$BUNDLES"/*/spec.json \
  --compact "$COMPACT" --shared "$SHARED" --tree \
  --fixed "$FIXED" --fast "$FAST" --dynamic_max "$DYNAMIC_MAX" --rowscale "$ROWSCALE"
```

Pass the same `--strategy`, `--pd`, `--tree`, `--fanout` and `--duplicate` options to both tools when changing a plan. In a fresh worker under the controller, run from an empty output directory. Use absolute paths supplied by the controller.

```sh
export PYTHONPATH="$PWD" LD_LIBRARY_PATH="$PROVIDER_DIR:$(dirname "$XRE_ELF")"
export K2RT_V04_ENABLE_SDNN=1 K2RT_V04_RESIDENT_IMAGES=1 K2RT_V04_MIXED_ENGINES=1
cd "$EMPTY_RUN_DIR"
python3 -B -m examples.dataflow.run --bundle "$BUNDLES/digits64/spec.json" \
  --native "$PROVIDER_DIR/libk2rt-v04-native.so" --native-sha256 "$PROVIDER_SHA" \
  --grants "$GRANTS" --pd both --execution resident --strategy auto --memory auto --samples 2 \
  --compact "$COMPACT/a/block.bin" --shared "$SHARED/a/block.bin" --tree \
  --fixed "$FIXED/a/block.bin" --fast "$FAST/a/block.bin" \
  --dynamic_max "$DYNAMIC_MAX/a/block.bin" --rowscale "$ROWSCALE/a/block.bin"
```

Expect 174 launches on each domain for this command. The runner checks every changed input against all logical reference bytes. It verifies all activation records, guards and immutable storage after the last request, writes `metrics.json` and stores one set of complete logical outputs in `y.bin`. The controller must also check queue deltas, exit status and retirement. Use eight repetitions for the two-input synthetic graphs and digits8. Zero-sign is a single SDNN command and needs mixed engines disabled. It is an offline diagnostic outside the final nine-graph table.

## Contracts and controls

- `Layer(w, shift, relu)` with integer shift in 0…30 yields signed codes using half-away rounding and saturation. A consumer treats those codes as unit-scale values. `shift=None` selects a per-row power of two and restores the following FP32 result in a separate SIMD command. Comparing those two contracts as equivalent would change the workload.
- The launch bounds include M at most 32 per tile and M × (K/32) at most 64. Edges are multiples of 32 through 1024. Terminal width may have a tail through 4096 columns. The planner accepts 1–64 logical rows subject to an eight-tile limit. It selects separate physical buffers on each PD. Kernels have no model identity.
- Each active domain finishes with one wait. `--execution fenced` instead ends every launch with a wait. `--memory hbm` requests separate HBM buffers. `--memory shadow` preserves workspace offsets in HBM. `--strategy single` and `stripe` are diagnostic overrides.
- Supplying the shared image permits a proof over every packed column. When eligible it replaces many group coefficients with one per column. `--tree` permits a separately proved A4W4 reduction using the compact image. Unsupported transformations retain the ordered device product. The selected images must pass their own gates. [Reduction proof](../../docs/research/reduce11.md)
- To repeat the fixed-edge host control, build `cc -std=c11 -O3 -fPIC -shared examples/dataflow/encode.c -lm -o control.so`. Use the same Python runner with `--execution host --control /absolute/path/control.so`, only the compact image, mixed engines disabled, and the v0.5.0-rc.1 Rust and native libraries. Each matrix still executes on the card. The intermediate FP32 download, explicit C conversion, code upload and additional wait all count. This control is unavailable for dynamic edges.
- For the [two-reader comparison](../../docs/research/fanout11.md), use `--fanout` and compare against `--fanout --duplicate`. Use `--dynamic_fast` with its own program in place of `--dynamic_max` for those archived measurements. No intermediate endpoint enters the host during a resident request.

The provider reports explicit transfer sizes. Physical memory-controller traffic, engine overlap, full framework execution and data acquisition are outside these metrics. [Results and evidence](../../docs/research/flow11.md)
