# Community FlashAttention on K200

Four unchanged MIT device kernels from `kunlunK200_lib` at `bd99c9d` ran
inside one K2RT-owned device graph. The graph computes the Q range on
the card, then launches KQ, ordered online softmax and PV for each key
block. The last softmax call flushes the last PV block into FP32 output.
The fixture uses four heads, four queries, width 64, contiguous FP16
Q/K/V and a variable causal prefix per query. The host supplies the
FP16-derived K and V maxima. [Pinned source](https://github.com/UnagiDojyou/kunlunK200_lib/tree/bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc/kernels) · [Graph API](../../examples/reuse13/FLASH14.md)

The two schedules use the same kernel sequence and write to separate
resident workspaces. One waits after every stage. The other waits once
after the last launch. The controller counts physical tasks for each case,
and the runner checks launch, wait and transfer counters on every timed
graph execution. After all runs finish, it downloads the last output of
each arm. Each pair of captured outputs matched all 1,024 attention words
bitwise. Errors use direct binary64 attention from the FP16 inputs. The
record gives the zero-based index of each run whose output was captured.
[Device record](flash14.json)

| Case | Device launches per run | Samples per arm | Fenced ms | One wait ms | Relative L2 | Max. abs. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 keys | 8 | 1 fenced | 0.155 | | `1.881e-5` | `3.645e-6` |
| 128 keys | 8 | 1 | 0.143 | 0.094 | `1.713e-5` | `3.252e-6` |
| 4,096 keys | 26 | 2 | 0.703 | 0.448 | `1.785e-5` | `6.271e-7` |
| 8,192 keys | 50 | 2 | 3.078 | 0.873 | `1.766e-5` | `3.963e-7` |
| 4,096 keys with residual consumer | 27 | 1 | 0.873 | 0.620 | `1.785e-5` | `6.271e-7` |

Times are medians for prepared graph submission and completion with resident inputs
and scratch. PD0 retired 382 physical tasks across these five cases. PD1
retired zero. The 4,096- and 8,192-key attention comparisons use forward
and reverse order with 512-key blocks. The 4,096-key residual graph passes
the FP32 attention output directly to the existing K2RT rows kernel on
the same stream. The last run of each arm matched the residual reference's
FP32 result, compact INT8 output and status bytes in the device runner.
Independent host replay from the saved output files checked attention at
128, 4,096 and 8,192 keys and both FP32 tensors from the residual graph.
The device runner checks guards and input bytes after the timing sequence.

## Verify and rerun

Verify the sanitized record with the standard library. To recompute from
raw output files, pass the directory containing the corresponding `fenced`
and `continuous` run folders. Each folder holds `y.bin` and, for the
residual case, `residual.f32`.

```sh
python3 -B tools/replay_flash14.py verify
python3 -B tools/replay_flash14.py verify \
  --readback attention-4096 "$attention_readback" \
  --readback residual-4096 "$residual_readback"
```

Build the original four images twice using the supplied upstream kernel
sources, compile script, MIT notice and qualified SDK archive. Build and
admit `rows12` separately for the residual case. The plan command uses the
recorded block size, prefix and arm order and admits both build outputs.
[Community build instructions](../../examples/reuse13/FLASH14.md) · [Rows build instructions](../../tensor/kl1_rows12/README.md)

```sh
bash examples/reuse13/flash14_build.sh "$sdk_archive" "$upstream_kernels" \
  "$upstream_license" "$upstream_compile_script" "$flash_build"
python3 -B tools/replay_flash14.py plan residual-4096 \
  --flash-build "$flash_build" --rows-build "$rows_build" \
  --license "$upstream_license" --out "$bundle"
python3 -B -m examples.reuse13.flash14 --native "$provider" \
  --native-sha256 "$provider_sha" --grants "$grants" --pd 0 \
  --images "$bundle" --plan "$bundle/plan.json" --out "$run"
python3 -B tools/replay_flash14.py run "$run"
```

The live device window supplies the mixed-engine provider, verified provider
identity and current owner grants. Use a fresh output directory.
