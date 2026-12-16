# MAIN46 GDN30 Q5_K rounding audit

This offline program checks a specific pair of 30-layer M1 captures using the original B and optional normal10 builds. Run the published eval/eval.py separately for each archive with its own external capture pins. Keep both outputs, including failed reports. The published GGML reference writes cpu-mid.bin and cpu-qkvz.bin. For older replay directories, supply --cpu with the directory containing an independent four-thread rerun of the same reference on the same input. Its Y and both outgoing states must match every original CPU SHA.

Run after generating the original B weights and the normal10 sparse supplement. Use a little-endian host, Python 3.10+, NumPy, and the original w5oracle and w13_radix4 modules on PYTHONPATH, as in the W13 host tests.

```bash
op="$ROOT/examples/main46/operators"
export PYTHONPATH="$ROOT:$op/w5:$op/w13_radix4"
python3 -B check_round.py "$FIRST" "$SECOND" "$PINS_FIRST" "$PINS_SECOND" \
  "$ROOT/examples/main46/native/weights/expected.json" "$PACKED" "$SPARSE" > replay.json
```

FIRST and SECOND are the two eval result directories. PACKED contains lNN directories. SPARSE includes manifest.json. The program checks both sets of raw capture hashes, the original gates, all packed planes, the 14 front and 16 back Q5_K projections, and the conditional readout of all 14 layers whose front is Q5_K. Successful audit execution requires the two original failed Y gates. It does not mark the graph as passing.

## Interpretation

* The same X or CPU mid gives identical SIMD8 and normal10 reference outputs for all 204800 words. The actual paired M1 boundary records agree on all 30 layers. The pair has no physical mid or Out digit readback.
* The independent AVX2 order model uses eight lanes of four consecutive products per K32. It accumulates the eight scaled integer subtotals separately, applies the gain and block factor with FMA across K256 blocks, accumulates the negative minimum contribution with a separate FMA, reduces lanes by offsets 4, 2 and 1 and adds the minimum last. This reproduces every captured GGML projection word. Binary64 approximates FMA here. Byte equality against GGML is required on these fixtures. Splitting just the minimum multiply and add differs on 80330 words. Neither current device projection retains these eight independent lane sums.
* The conditional readout uses the actual captured updated recurrent state, the original convolution history, taps, the recomputed front and the arithmetic order of the existing CL middle and recurrent readout. It reproduces 28672 device Y words across 14 layers. It does not validate how the state was updated. Mid, gain and digit values below are reconstructions.
* On layer 8, index 1628 of the IQ4_XS output input scales to −9.5 in GGML and −9.49999428 in the reconstruction. On layer 17, index 2211 of the Q5_K output input scales to −44.49999237 and −44.50000381. For this replay the latter CPU value differs by one binary32 step from the earlier published boundary diagnosis. Both CPU values map to −44. The peak and the selected value both matter.
* Changing only the disputed output digit to its CPU value with all other digits and all gains held fixed reduces relative L2 from 1.069e-3 to 2.298e-7 on layer 8 and from 8.789e-4 to 9.055e-7 on layer 17. The counterfactual cannot replace an observed result. Keep the original 1e-4 relative L2 and 3e-4 absolute gates. Do not bias ties, insert a tolerance near halves or hard-code indices.
* For future physical checks the B inspector expects the replicated W5 bq panel. The normal10 Out plan uses bq4, bsums4 and bgain4 instead. Its first 128 64-byte panels contain 32 int8 digits followed by 32 zero bytes. The second stream and final 1024 bytes are zero. Use the mode-specific layout before interpreting an actual capture. No hardware probe is included.

The code models the order of the MAIN46 SIMD8, W13, IQ4_XS, Q6_K and GDN sources and the x86 GGML Q5_K dot product. No model, activation or binary is distributed here.
