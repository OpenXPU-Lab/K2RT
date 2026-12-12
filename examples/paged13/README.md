# Reproduce paged FP32 attention on KL1

Run the commands from the repository root with Python 3.10 or newer.
Build the pinned CL image twice in the disconnected KL1 build environment
before preparing a suite. [Kernel ABI and build instructions](../../tensor/kl1_paged13/README.md)

```sh
# Add --max-context to replay both linked layouts at 4,096 and 16,384 tokens.
python3 -B -m tensor.kl1_paged13.proof "$build"
python3 -B -m examples.paged13.fixtures "$build" "$fixtures" --suite long
python3 -B -m examples.paged13.run \
    --plan "$fixtures/k4096/plan.json" --image "$fixtures/paged13.bin" \
    --native "$provider" --native-sha256 "$provider_sha" \
    --grants "$grants" --pd 0 --out "$run"
python3 -B -m examples.paged13.replay --run "$run"
```

The output directories are new paths with existing parents. The fixture
command checks both linked build artifacts, rejects invalid launch geometries,
and saves the generated binary64 references. The `first` suite adds exact
linked replay hashes for masking, poison, malformed metadata and the rejected
launch. The `long` suite covers 4,096 and 4,099 tokens. The `max` suite covers
16,384 tokens and a 16,381-token partial page with concentrated logits.
`--reverse` reverses the starting order.

Run hardware commands in an isolated, controller-owned device window using an
admitted native provider and grants. The controller records kernel issue counts
and checks device and owner retirement. The worker checks each buffer's guards
and input bytes, regenerates the binary64 oracle, and saves output bytes plus the
per-sample software counters. Paired outputs must agree byte for byte. The two
layouts use identical data geometry, masks and FP32 math. Only the physical
cache slot order and page-table resolution differ.

Each layout gets a first resident launch after its inputs have been uploaded.
The longer cases then take four warm pairs, alternating contiguous-first and
paged-first order. The host wall clock measures one native graph launch plus
its wait. Allocation, image binding, transfers and CPU oracle work are outside
this interval. Replay reports every pair and median ratios by order.

## Recorded PD0 run

```sh
python3 -B -m examples.paged13.replay --recorded docs/research/paged13.json
python3 -B -m unittest examples.paged13.test_paged
```

The recorded file contains output bytes, exact queue deltas and software timing
counters from all eleven cases. Replay recalculates each comparison and tests
all 20 readbacks against the binary64 oracle. The highest absolute error was
`4.17e-7`. [Device readbacks and timings](../../docs/research/paged13.json)

| Maximum visible tokens | Contiguous warm median | Paged warm median |
| --- | ---: | ---: |
| 4,096 | 14.944 ms | 14.955 ms |
| 4,099 | 14.959 ms | 14.909 ms |
| 16,384 | 57.990 ms | 58.296 ms |
| 16,381 | 56.858 ms | 56.869 ms |

The timing differences stayed within 0.6% for these fixtures and varied in
direction. The test measures a single CL attention operator with a shared KV
cache and 32-element heads.

## Second domain

The same record includes a reverse-order PD1 run through the public runner at 16,384 and 16,381 tokens. Twenty physical launches retired. At 16,384 the warm medians were 57.89 ms contiguous and 58.29 ms paged. The two layouts produced identical FP32 bytes. This extends placement coverage without claiming a latency gain.
