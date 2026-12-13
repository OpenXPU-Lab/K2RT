# K2048 RMSNorm with a certified FP32 activation peak

The first launch accumulates the same eight partial square sums as the prior fusion. Its 64-byte records also carry the peak FP32 word from `abs(x*gamma)` and a certification flag. The second launch verifies whether the recovered peak can determine the original quantization exponent; when the eight-word bound straddles a threshold, or the range is unsuitable, each affected worker computes the exact full-slice peak. The encode operation always evaluates `(x * factor) * gamma`, rounds each digit to nearest even, and emits the existing paired codes, scale, status and padding. There is one writer per 64-byte metadata record and each worker writes its own consecutive groups.

The dynamic proof compares all record and output bytes against the earlier fusion and an independent FP32/integer reference. Device controls share the same original scalar RMS input, gamma and output. A then uses the single-stage exact pack. B and C use partitioned scalar and SIMD packs. D and E time the previous and certified-peak fusions respectively. Each arm has one terminal wait and a fresh destination sentinel. The original ordered and segmented sums have separate references. Invalid-row tests run only D/E.

```sh
bash /src/tensor/kl1_hpc_rms_peak/build.sh
python3 -B -m tensor.kl1_hpc_rms_peak.proof "$build" "$old_rms" "$exact_pack" "$split_pack" "$fixtures" --out "$certificate"
```

On the workstation `machine/rms_peak.py tag diag gamma-nan input-nan total-overflow` verifies the three selected diagnostics, four tasks each. `machine/rms_peak.py tag real decode holdout --pairs 4` verifies the five-arm schedule, 60 tasks per case in the selected domain. `generated gen-safe gen-boundary` exercises multi-arm finite synthetic data. The workstation command is a dry run by default. Linked image manifests, test input hashes and exact statistics are required for the selected case and partition.

Select `--shift 4` or `--shift 5` for 32 or 64 encoder workers. These two settings use a separate linked certificate for the five real cases. `--arms CDE --pairs 6` stages 49 tasks per process and retains the partitioned SIMD control, the old fusion and the selected new fusion.
