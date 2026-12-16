# Optional Q4_K W13/EW output for GDN M1

[Adapter](out_plan.py) · [Standalone K200 component evidence](evidence.json) · [Command checks](test_out_plan.py)

Use the MAIN46 W13/EW provider and the [existing Pair](../w5/plan.py) for layer 2, 34 or 38. This opt-in plan changes only the Q4_K Out representation. It uses a resident F32[4096] view from the middle, two launches and the layer's existing tail wait. Other output formats are rejected. Q5_K still uses the materialized P implementation wherever it occurs.

```python
import gdn_middle, out_plan, plan, w13ew
if entry["output"]["format"] == "Q4_K":
    p = out_plan.layer(entry, gdn_middle, w13_out=w13ew)
else:
    p = plan.layer(entry, gdn_middle)
views = p.views(arenas, parity)
ops = p.commands(views, caps, pd)
```

Pack one Q4_K Out tensor using [k2rt42_pack_affine_w13](../../../main45/operators/dense/w13/affine.h) with bits=4, K=4096, 4,194,304 B low, 524,288 B header and no masks. Bind low as blow4. Expand the same header using MAIN46 wire.weight_meta(header,4096,2048) and bind the four planes as bmeta4 (1,179,648 B). Discard the temporary header after packing. The owner must validate the provider, original tensor identity, image hashes and physical placement, and check status before committing any state. The weight and scratch layouts change, so rebuild the layer's arenas and bindings when switching providers.

Per changed layer, this saves 3,538,944 persistent bytes and 1,146,368 scratch bytes relative to the W8 bridge. It adds 655,360 persistent bytes relative to raw Q4_K. Across all 30 GDN layers the mock inventory needs 1,013,602,816 weight bytes, 328 launches and 30 waits. The largest scratch request remains 4,569,088 bytes. This is a sizing result. Admission still belongs to the owner.

## Validation boundary

Supply Native17, gdn46, w5, the mainline gdn_middle and the mainline w13ew modules on PYTHONPATH. Run `python3 -B test_out_plan.py` for 30 inventory entries, either PD and both state parities. It exercises 600-byte records against the existing mock prepare boundary. The three new resident compositions have no hardware timing.

Separately, MAIN46 E3 measured the Out component on PD0 using three real inputs for each of the three layers. The retained records include 552 verified readbacks. CPU and device outputs each matched their respective frozen references. The 36 timed comparisons (ABBA and BAAB, after AB and BA) had medians 268.637 µs on CPU with four threads and 694.971 µs on K200 including H2D, launches, wait and D2H. Device graph median was 648.326 µs. Weights were resident. CPU was faster in every pair. Keep CPU execution available for isolated calls. A resident layer needs its own complete comparison.
