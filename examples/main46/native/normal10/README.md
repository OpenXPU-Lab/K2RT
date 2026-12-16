# Opt-in normal10 for the MAIN46 B resident GDN30 owner

This addition requires the B version of native/gdn and [the isolated W13 radix-4 source package](../../operators/w13_radix4/). Keep the existing build_joint.sh entry for SIMD8. Select this path only at build time and open a new owner. No kernel, handle, pool, state or cache is replaced in a live session.

## Rebuild

Use a clean checkout with LF files, the normal MAIN46 B inputs, Linux x86-64, Python 3.10+ and GCC. Build the two encoder and two SDNN images twice as documented in the W13 package. R4_BUILD below is their output root with a and b subdirectories. Produce SPARSE using [the packer](PACKING.md). PACKED stays the original B weight tree. Both trees must remain available at their original paths while the owner runs. The 60 additional files total 554,958,848 bytes on disk. The owner loads one representation per projection.

```bash
set -euo pipefail
d="$ROOT/examples/main46/native/normal10"
bash "$d/build.sh" "$ROOT" "$SO" "$M4" "$BASE" "$B_IMAGES" "$PACKED" "$WIDE" "$R4_BUILD" "$SPARSE" "$NEW_OUT"
bash "$d/check.sh" "$ROOT" "$NEW_OUT/mode"
```

The result is NEW_OUT/joint/libk2rt46-joint.so and the matching assets directory. Use a fresh output each time. The wrapper copies the native build inputs, calls the original build script in that isolated tree, and keeps the GDN state cache and the existing error/retirement code. The original 194 weight paths remain under gdn/weights. Only 60 paths use gdn/normal10. The B manifest, all 60 supplemental hashes, the two original encoder identities and both new ELF/loader pairs are checked. Keep the owner's normal health, capacity and admission checks. A build pass does not authorize dispatch.

## Integration contract

The generator parses the pinned B descriptors. Only the 14 Q5_K QKVZ projections and 16 Q5_K Out projections change. Each uses a CL encoder then an SDNN kernel. Both domains reuse d46enc and encode. The three former W5 roles leave this GDN registry. The two new roles r4front and r4back use the qkvz and out artifacts, respectively. Each domain has 17 GDN roles. Two handles come from the existing head owner, so the GDN binder issues 15 new registrations per domain. Other projections, including the B Q4_K Out route, remain intact. No E1 images are used.

| Domain | Layers | Front / back replacements | Weight pool B | State pool B | Scratch B | Added pool B | Launches / waits per row |
|---|---:|---:|---:|---:|---:|---:|---:|
| PD0 | 17 | 10 / 11 | 598690560 | 74680320 | 3654400 | 25949184 | 161 / 17 |
| PD1 | 13 | 4 / 5 | 453053184 | 57108480 | 4578816 | 11141120 | 137 / 13 |

The B route uses 328 launches per traversal. The resident normal10 variant uses 298 and keeps all 30 waits. This count includes the B Q4_K output selection. The isolated W13 operator tests compare against a different 331-launch plan using the W8 bridge. Both state directions keep their original layer IDs, PDs, history/state offsets and cache publication rules. The host suite verifies 60 cached plans, 894 launches and 90 waits across three rows per layer. Invalid status, invalid counter and launch-failure cases must retire without publishing failed outputs. Counters refer to the GDN component alone.

## Evidence

[Dense14 measurements](dense14.json) cover six archived inputs from layer 10 on PD0. Each input ran once through standalone SDNN, once through GGML CPU4 and once through the two-launch projection. All 116 guarded read checks passed. The complete device output matched the independent ordered reference and the isolated result byte for byte. CPU and device use different reduction order. Device medians include input upload, the graph with its wait and output download. Setup, static weight upload and guard checks are outside those intervals.

| Projection | CPU4 median ms | Device median ms | Maximum relative L2 vs GGML |
|---|---:|---:|---:|
| QKVZ | 1.166215 | 1.827739 | 1.190e-7 |
| Out | 0.428760 | 0.885841 | 1.520e-6 |

The measurements are precision diagnostics with three inputs per end. There were no balanced timing repetitions. Hardware validation of the complete resident GDN30 replacement and generation performance belongs to the integrating owner. For rollback, use the unchanged B build and its original assets in a fresh session.
