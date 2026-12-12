# Community FlashAttention in a K2RT device graph

K2RT binds the original MIT range, KQ, ordered online softmax and PV images
from `kunlunK200_lib` at `bd99c9d`. The four image identities match two
independent source builds. The runtime uses the mixed-engine K2RT provider
and one owner stream. [Upstream source](https://github.com/UnagiDojyou/kunlunK200_lib/tree/bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc/kernels)

`compile_graph` accepts aligned, bounded `View`s for caller-owned buffers.
`configurations` serializes the two native config buffers. The qualified
layout uses contiguous FP16 `[head, token, channel]` Q/K/V, with four queries,
four heads and width 64. The FP32 mask uses a contiguous prefix for each
query. FP32 output is `[query, head, channel]`. Supply an exact FP16-derived
global absolute maximum for each of K and V. The range kernel computes the
four Q maxima inside the graph. A scratch allocation serves as both score
input and probability output for ordered online softmax. The final online
call flushes the last PV block into the output view.

At 4,096 keys with 512-key blocks, K2RT replayed the 26 dependent device
launches both with stage-by-stage waits and with one terminal wait. Each
arm ran twice in AB/BA order. K2RT counted launches and waits on each run.
The last resident output of each arm was downloaded after the timing
sequence. The two captured outputs matched all 1,024 words bitwise and had
relative L2 error `1.785e-5` and maximum absolute error
`6.271e-7` against direct binary64 softmax. The synchronized replay medians
were `0.703 ms` with stage waits and `0.448 ms` with one terminal wait.
PD0 retired 104 physical tasks and PD1 retired zero. Input bytes and allocation
guards were checked after the timing sequence. Each run checked that no device
commands remained pending.
[Device record](../../docs/research/flash14.json)

The 8,192-key comparison replayed the same four kernels with sixteen
blocks and fifty launches per run. PD0 retired 200 physical tasks. The
two captured outputs again matched bitwise. Maximum absolute error was `3.963e-7`
and relative L2 error was `1.766e-5`. Two synchronized observations per arm
were `2.966/3.191 ms` with stage waits and `0.867/0.879 ms` with one wait.

## Rebuild and run

Use a disconnected Linux environment with the repository mounted at `/src`,
the qualified XTDK archive, a caller-provided tree containing the nine pinned
upstream kernel files, the upstream `compile-xpu.sh` and its MIT notice. The
build script uses the original compile flags and retains the linked ELF,
entry, listing and raw image for independent admission. The plan bundles
the admitted raw images with their MIT notice.

```sh
bash examples/reuse13/flash14_build.sh "$sdk_archive" "$upstream_kernels" \
  "$upstream_license" "$upstream_compile_script" "$build"
python3 -B -m examples.reuse13.flash14_prepare plan --build "$build" \
  --license "$upstream_license" --out "$bundle" \
  --keys 4096 --block 512 --prefix 0 511 2051 4096
```

The K200 window supplies live grants and the admitted mixed-engine provider.
Use a fresh output directory. The runner measures only graph execution and
synchronization. It downloads outputs and verifies guards after timing.

```sh
python3 -B -m examples.reuse13.flash14 --native "$provider" \
  --native-sha256 "$provider_sha" --grants "$grants" --pd 0 \
  --images "$bundle" --plan "$bundle/plan.json" --out "$run"
python3 -B -m examples.reuse13.flash14_replay --run "$run"
python3 -B -m examples.reuse13.flash14_replay --recorded docs/research/flash14.json
python3 -B -m unittest examples.reuse13.test_flash14
```

The built-in fixture uses FP32 mask values of zero and negative infinity.
Each physical block has a multiple of 32 keys and at most 512 keys. The
guarded fixture checks arbitrary visible prefixes within the physical
extent, including a fully masked query and prefixes ending within a block.

To compose a residual consumer, add `--rows-build "$rows_build"` when
generating the plan. Supply the independently rebuilt `rows12` image from
its [existing build and proof](../../tensor/kl1_rows12/README.md). The graph
passes the Flash output as eight contiguous 128-word rows into the existing
FP32 residual add and compact INT8 encoder. The runner checks the residual
sum, INT8 codes and status bytes against the row reference.
