# Shared KL1 weight archive

From the repository root, with a fresh absolute output directory, run

```bash
(cd native/kl1 && sha256sum --check --strict packers/SHA256SUMS)
CXX=g++ bash native/kl1/build.sh "$PWD" "$OUT"
ar t "$OUT/libk2rt-native-weight.a"
```

The first command is a source-only check. The build repeats it, runs both
host tests at O0 and O3 under UBSan, and creates the ten-member PIC archive
in its original order. Use Linux, Bash, GNU coreutils, a C++17 compiler
with UBSan and GNU ar. The default build reads no files under `examples/`
and needs no model, SDK or device. For the Native17 ABI use the
[original compiler and numerical options](../iq/resident/REBUILD.md).

For a minimal source checkout preserve the paths in [SHA256SUMS](SHA256SUMS)
relative to `native/kl1`, plus the manifest, [build script](../build.sh)
and this directory's `.gitattributes`. Retain the notices below. Preserve
the original mixed line endings in `out46/pack.h` and `w13ew/pack.h`.
The input digests identify source files. Record the compiler, options,
test results and resulting archive digest separately for each build.

## Compatibility

The [NativeWeight translation unit](../native_weight.cpp) is also pinned
by older owner builds. Its original quoted names resolve through the ten
forwarding includes in `include/` using `-iquote`. They contain no packing
logic. All compiled implementations come from this directory and the
shared [WSD source](../iq/host/wsd43.cpp). Link this archive only once.

The optional third argument retains the historical preview parent for
comparison. When supplied, its nine files under `main46/operators` must
either match the accepted inputs byte for byte or be the exact forwarding
includes in the current archive with byte-identical targets. A mismatch
stops before output creation. For experiments with changed historical inputs
use the original build at the revision below and a separate identity.

## Source and license notices

K2RT contributions retain the repository [Apache License 2.0](../../../LICENSE),
[NOTICE](../../../NOTICE) and [third-party notices](../../../THIRD_PARTY_NOTICES.md).
The following source objects match K2RT revision
`10c47a73670fbe693d826411caaf8d6cc9bbc75b`. The old filenames are regular
forwarding includes. They work in a full source archive without symlinks.

| Original source under examples | Archive source |
| --- | --- |
| `main45/native/pack.inc` | `pack.inc` |
| `main45/operators/dense/{out46,w13ew,w8k32}/pack.{cpp,h}` | The same three subdirectories here |
| `main45/operators/dense/w13/affine.{cpp,h}` | `w13/affine.{cpp,h}` |
| `main46/operators/{iq4,w5}/pack.{cpp,h}` | `iq4/pack.{cpp,h}` and `w5/pack.{cpp,h}` |
| `main46/operators/q5_lane8/pack.h` | `q5_lane8/pack.h` |
| `main46/operators/w13_radix4/{normal,pack}.{cpp,h}` | `w13_radix4/{normal,pack}.{cpp,h}` |
| `main43/native/src/wsd43.{cpp,h}` | `../iq/host/wsd43.{cpp,h}` |

Keep the [upstream MIT license](LICENSE.upstream), Copyright (c) 2026 Deelon.
The Q6_K packer in `pack.inc` comes from UnagiDojyou/kunlunK200_lib
revision `6c710210`. The fixed output adaptation in `out46/pack.cpp`
retains the source digest, description of changes and MIT notice.
Retain the [IQ notices](../iq/THIRD_PARTY_NOTICES.md) and the embedded
ggml MIT notice for the packed IQ3_S grid.

