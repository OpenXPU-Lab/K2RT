# MAIN46 GDN IQ4_XS integration

The unified pack API operates on either exact matrix shape, with a reversible layout containing contiguous W, S and D planes and 256-byte plane alignment. The matrix owner admits the identity and range of each plane and borrows the same Native17 session. A packed view does not take ownership of the allocation. See pack.h for validation and minimum requirements and capacity.json for scratch and resident estimates.

All 14 real matrices pass the source pack round trip, ordered reference checks and the pinned GGML comparison. The F32-to-Q8_K encoder also passed device validation as the input to both IQ4_XS projections in the L30 three-step GDN chain. That chain used continuous state, seven physical data pools, 39 launches and three waits. The final output's relative L2 against the original GGML capture stayed at or below 3.669e-7. The L30 source lowering and precision ledger are in the l30 directory.

The single-window acceptance controller reused the existing three admitted images and verified all 14 real matrices on one device domain. It covered 42 positions, with 26,738,688 partial sums and 393,216 output words verified exactly. See device-coverage.csv and device-result.json. Production enablement has a separate placement and comparison gate. Earlier paired shapes continue to route to CPU by default.
