# KL1 resident request selection

Run from the repository root. Budgets are bytes for PD0 and PD1, respectively.

```sh
python -IB examples/kl1_v04/portfolio_compare.py --allow-different-arithmetic --budget-bytes 5200000000 3000000000
python -IB examples/kl1_v04/portfolio_compare.py --allow-different-arithmetic --budget-bytes 3600000000 1600000000
```

The first command selects `head6-dual-siblings`. The second selects `compact-reuse`. `--arithmetic folded-nine`, `--arithmetic folded-head6`, or `--arithmetic compact-paired` limits the selection to that arithmetic. `--exact` requires bitwise evidence against the original Q8 computation. None of these candidates provides that guarantee.

| Recipe | Resident request score | PD0 budget floor | PD1 budget floor |
| --- | ---: | ---: | ---: |
| `fold9` | 626.113 ms | 4,413,456,384 B | 2,910,978,048 B |
| `head6-dual` | 619.450 ms | 4,280,680,448 B | 2,778,202,112 B |
| `head6-dual-siblings` | 599.619 ms | 5,073,010,688 B | 1,983,643,648 B |
| `head6-dual-one` | 635.053 ms | 6,976,307,200 B | 0 B |
| `compact-sliced` | 5,133.420 ms | 3,594,256,384 B | 1,504,575,488 B |
| `compact-reuse` | 4,094.721 ms | 3,591,503,872 B | 1,502,478,336 B |

The two pinned ledgers cover eight device windows with three 42-layer requests each. Every request prefills the same 28 tokens, then commits five natural decode calls. The eight windows produced the same greedy IDs. The independent FP64 check covers all 130,560 logits at all six steps, with top-1 agreement and relative L2 at most 0.001. Compact sliced and compact reuse also match bitwise across their 18 complete rows. The folded and compact numerical contracts use different arithmetic. [Folded topology calibration](fast16-topology.json), [compact calibration and cross-check](../../examples/kl1_v04/portfolio_compact.json).

The request clock includes input preparation, dispatch, synchronization, output materialization, and greedy selection with weights and images already resident. Loading, packing, and post-request validation are outside that clock. A recipe's score uses the largest observed three-request median if it has more than one window. Each budget floor uses the larger of page-rounded allocations and sampled HBM. These are measured choices for one fixture and one hardware stack. Cross-route latency was compared from the existing independent windows.

To emit runner arguments, add `--bundle BUNDLE --weights MODEL --native PROVIDER --grant GRANT --out OUTPUT`. Supply files for the selected recipe. `--preflight` additionally prepares the actual public graph and checks the checkpoint and external reference pins, image catalog, commands and allocation plan against the selected evidence. This offline step does not open the native provider. The emitted arguments carry its expected SHA-256, which the runner checks before opening the device. The JSON fields `argv` and `runner_environment` specify the command and runtime settings for an authorized window with the selected SDK and owner libraries.

Run the selection tests with `python -B -m unittest examples.kl1_v04.test_portfolio_compare`.

## Independent device selection

With both arithmetic families explicitly permitted, the controller invoked the same public chooser twice. It matched the six rebuilt command digests, allocations, resident assets and native binary before running the selected programs. The only policy input changed was the pair of logical budget limits. The device remained physically unchanged. The final calibration is fixed to the published hashes. Earlier development windows with different calibration hashes were excluded from this check.

| Budget PD0 / PD1, decimal GB | Selected | Median resident request | Decode over 15 tokens | Maximum relative L2 vs FP64 |
| --- | --- | ---: | ---: | ---: |
| 5.2 / 3.0 | head6-dual-siblings | 593.582 ms | 15.681 tok/s | 0.000569 |
| 3.6 / 1.6 | compact-reuse | 4111.758 ms | 6.735 tok/s | 0.000744 |

[Independent evidence](portfolio16-check.json) includes wall, prefill, decode and first-result latency in nanoseconds, in that order. The two windows ran three requests each. The output hash for every full vocabulary row equals the corresponding calibration output for its own implementation. All 36 rows matched the FP64 ordered top five. Different arithmetic families have different FP32 outputs. Neither qualifies for the original bitwise Q8 contract.

The compact route is capacity-driven. Its FP32 prefill took about 3.36 s versus 0.274 s for the folded graph. Compact weights currently coexist with a separate prefill layout. Amortizing encoding and launch costs cannot remove that prefill interval. Work on multi-row K32 activation tiles and a common persistent weight layout needs new image admission and full numerical comparison.

```sh
python3 -B -m unittest examples.kl1_v04.test_joint_holdout examples.kl1_v04.test_portfolio_compare
```
