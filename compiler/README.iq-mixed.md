# Mixed IQ2_S GU and IQ3_S Down, offline study

Based on MAIN68. Run from the repository root with Python 3.10+.

    python -B -m unittest compiler.test_kl1_iq_mixed

Call compiler.kl1_iq_mixed.inspect_blocks with an immutable row-major tuple of
Top8 IDs and a tuple of (start_row, row_count) intervals from the caller.
Each interval covers 1 to 32 rows. Counts below four are tails for study only.
The result uses the existing Native96 route and Slot types. The gather ceiling
counts groups of four occurrences, including natural groups. It grants no
noncontiguous access rights. Capacity covers only raw GU plus derived Down
weights. Source GGUF Down remains external. Adjacent reuse assumes a drain
before eviction and a single unchanged layer and generation. No residency
survives a call. Supply a separate budget for code, guards, alignment, scratch,
pools and transfers. No price, launch or change to the existing registry.

compiler.kl1_iq_wsd.pack_down is an independent host oracle for MAIN43.
It takes the original positive odd magnitude codebook as bytes. Tests read
the packed grid from examples/main43/native/src/wsd43.cpp, retaining that
file's Apache-2.0 AND MIT notices. The test inverts W/S/D back to GGUF bytes.
It does not compile the C++ packer or prove device numerics. The generic
panel shape does not expand the device shape allowlist. This study leaves
activation quantization, IQ2_S decode, fold, arithmetic and ABI unchanged.
Remove these standalone modules and tests to withdraw the study.
