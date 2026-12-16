# Dual-domain Q6 diagnostics

This source-only overlay reproduces the Q6 header used for the isolated widea diagnostic. The diagnostic alternates A and B schedules on one owner thread. A submits and waits on PD0 before submitting and waiting on PD1. B submits to both domains before the same two waits. Uploads, downloads, quantization, output order, numerical guards and original head logging remain unchanged. Per-domain stamps use a common monotonic host clock. They record submit and wait observation intervals.

## Build and check without a device

Use Linux, Bash, Python 3.10 or newer and a C++17 compiler with UBSan. Start in this source directory. Supply paths relative to the checkout or current directory. The five test arguments are the published MAIN45 Q6 header, the public KL1 common header directory, the staged Native17 provider header directory, the matching Native17 base include directory, and a fresh output directory.

```sh
bash test.sh \
  K2RT/examples/main45/native/q6.hpp \
  K2RT/native/kl1 \
  stage-provider/source/backends/kl1/v04 \
  stage-provider/source/include \
  out-test
```

Use the public `stream_batch.h` and `native_weight.h` from the same MAIN46 native support as the staged provider. The underlying provider headers come from the MAIN45 Native17 or MAIN46 provider stage. The tests use a fake Native17 ABI. They do not load a driver, a model or a runtime library. They build the exact reviewed header, check both submit orders and shard boundaries, and reject malformed summaries and incomplete ABBA samples.

For a full provider build, prepare a fresh MAIN46 Wide native source stage using the published Wide and common native integration steps. Build the diagnostic header from that stage's original Q6 header, then use it in the same source slot of the fresh build and rerun the existing provider compiler. Keep the validated Native17 dependency and all matrix images unchanged.

```sh
python3 -IB stage_header.py stage-wide/q6.hpp staged-q6.hpp
cmp staged-q6.hpp out-test/q6.hpp
```

The standalone mock yields 24 decode records and eight matched comparisons from requests one and two plus three and four. The two final decode positions in each request remain in the accounting ledger and are excluded from timing comparisons. Synthetic timings have no device significance.

## Export and replay a timing receipt

Run the exporter inside the authorized environment. Pass the fetched evidence directory with the pinned historical fixture, original request and response files, original head log, original dualproof verification, process retirement and start/end queue receipts. The exporter requires all original requests and sampled IDs to match the frozen fixture and independently reproduces the original verified report. The fresh output contains only ordinal positions, arm labels, relative host timings and queue deltas. It excludes prompts, token values, output text, absolute times, paths, host identity, device serials and raw logs.

```sh
python3 -IB convert.py export fetched-evidence result.json
python3 -IB convert.py verify result.json
```

The verifier reconstructs the matched comparisons from the redacted rows and rejects unknown fields and altered timing or queue totals. It needs only the redacted receipt and this source bundle. The redacted receipt supports arithmetic verification of the reported comparisons. The exporter supplies the original-input and original-receipt checks, which require the private originals.
