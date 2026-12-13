# Measured precision and placement choices for the folded model

One KL1 K200 ran the same resident 42-layer Q8_0 model and the same 28-token prompt. Each process completed three natural greedy requests. A request returned six IDs, with five decode steps after the prefill result. The existing nine-term fold is the three-weight-plane control. The candidate retains three weight planes for body projections and uses two weight planes only for the very wide projection admitted by the rectangular shape rule. The existing dual-port MAC consumes the two-plane operand using the three original activation rows, and the existing rectangular reducer sums six terms. [Lowering](../../compiler/v04/fast16_rect.py) · [Rectangular layout](../../compiler/v04/rect.py)

## Folded control and narrower projection

| Order | Recipe | Median request (ms) | Decode tok/s | Peak simultaneous HBM (B) |
| --- | --- | ---: | ---: | ---: |
| A | Nine-term fold | 626.113 | 15.290 | 7,324,434,432 |
| B | Two-plane candidate, cost-aware | 599.508 | 16.361 | 7,058,882,560 |
| B | Two-plane candidate, cost-aware | 619.450 | 15.541 | 7,058,882,560 |
| A | Nine-term fold | 619.844 | 15.606 | 7,324,434,432 |

The forward arms ran in separate guarded windows. Both reverse arms shared one guarded window. All six arms in this report used the same executed native provider and Rust owner binaries, device stack, checkpoint and independent FP64 reference. The first control staged different provider source digests and compiled to the same native provider binary. [Recorded source and binary identities](fast16-abba.json)

The candidate saved 267,387,008 B of resident weight payload and 265,551,872 B at the simultaneous sampled HBM peak in both orders. It shortened the request median by 4.25% in the forward comparison and 0.064% in the reverse comparison. Decode throughput increased 7.00% forward and decreased 0.42% in reverse. The memory reduction repeated in both orders. The throughput result depended on order.

Each arm passed all 18 independent FP64 comparisons, including matching top-1 and ordered top five. Worst relative L2 was 0.000552 for the control and 0.000569 for the candidate. Between the two precisions, 2,349,570 of 2,350,080 FP32 words differed in each complete arm. The initial runner allowed 0.01 in its matrix comparison. The independent replay applied 0.001 to the original arrays, and subsequent runs explicitly configured 0.001 in the runner. The archived forward candidate labeled the weight-plane count incorrectly. Its original log remains intact and the public replay derives the two-plane width from the rectangular reducer geometry.

## Placement with the same precision

| Candidate placement | Median request (ms) | Decode tok/s | Peak PD0 / PD1 HBM (B) | Physical tasks PD0 / PD1 | Host-staged bytes per direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cost-aware, two windows | 599.508 / 619.450 | 16.361 / 15.541 | 4,280,680,448 / 2,778,202,112 | 20,808 / 6,156 | 260,315,136 |
| Siblings | 599.619 | 15.353 | 5,073,010,688 / 1,983,643,648 | 20,556 / 3,132 | 141,096,960 |
| One domain | 635.053 | 13.605 | 6,976,307,200 / 0 | 22,104 / 0 | 0 |

The sibling layout reduced cross-domain staging by 45.8% and moved 792,330,240 B of the sampled peak onto PD0 relative to cost-aware. It finished the full request near the faster cost-aware window, with slower decode than either cost-aware window. The single-domain layout removed cross-domain staging and had the slowest median request and decode throughput. Its smaller aggregate peak came with a larger requirement on PD0. Siblings and one domain each have a single three-request window. Their complete logits match the cost-aware candidate bit for bit across all 18 arrays in each topology comparison. [Per-call counters, full-array digests and relative memory samples](fast16-abba.json)

## Reproduce the selection

The registry checks model, reference, provider, owner and hardware identities. A topology's per-domain capacity is the greater of page-rounded planned allocations and measured peak HBM. It scores each recipe using the slowest window median, retaining that window's three original request samples. The seed data reproduces the recipe selected for the reverse-order run. The expanded data includes all six observed arms. The execution entry accepts the two explicitly trusted calibration pins shown below and verifies the file bytes after normalizing line endings to LF.

```sh
python3 -IB examples/kl1_v04/fast16_review.py --recorded docs/research/fast16-abba.json
python3 -IB examples/kl1_v04/fast16_portfolio.py --calibration docs/research/fast16-calibration.json \
  --expected-sha256 e5b2352cf29b613781bed7f01ca28e76d056ae402e5b8ed0d1c7396a3d7c0427 \
  --budget-bytes 4500000000 3000000000
python3 -IB examples/kl1_v04/fast16_portfolio.py --calibration docs/research/fast16-topology.json \
  --expected-sha256 b24ea5ada5bdd6afddb97781c66ff46fe74f6934ba7ef393f566516fb25360f7 \
  --budget-bytes 5200000000 3000000000 > decision.json
```

With a 4.5 GB PD0 limit and a 3 GB PD1 limit, the seed contains both eligible precision arms and selects the cost-aware candidate. The expanded data also selects cost-aware at those limits. At 5.2 GB for PD0 and 3 GB for PD1, the sibling layout becomes eligible and ranks first on the full-request metric. The application adapter emits the selected lowering parameters with a decision digest. [Application adapter](../../examples/kl1_v04/fast16_portfolio.py) · [Topology calibration](fast16-topology.json)

## Public runner and holdout

The standalone front end converts the decision to arguments for `examples.kl1_v04.run`. `--emit-argv` prints the argument array. `--preflight` checks the archived graph and exact prepared plan without opening a device. The operator-supplied bundle contains `assets`, `reference`, `simd-v2`, `encoder`, `aux`, `stacked`, `wide_sum`, `vec7`, `merge7-general`, the selected `compact7` images, the `mac14*` image directories and `tune14.json`. It uses the same admitted archives as the measured workload.

```sh
python3 -IB examples/kl1_v04/fast16_runner.py --preflight \
  --calibration docs/research/fast16-topology.json --decision decision.json \
  --bundle "$BUNDLE" --weights "$GGUF" --native "$PROVIDER" \
  --grant "$GRANT" --out "$NEW_OUTPUT_DIRECTORY"
```

To execute, the operator invokes the same front end inside its exclusive controller window with `--execute --sdk "$SDK" --snapshot "$FRESH_SNAPSHOT"`. It validates the loaded driver identity and the provider, Rust owner, XRE and XDNN binaries. The runner checks the model bytes and grants before opening the device. The front end checks the exact command, image and allocation identities from the plan used by that invocation, enforces the 0.001 greedy threshold and verifies the original NPZ arrays after successful native retirement. The outer controller supplies physical queue, health and resource-retirement evidence. [Standalone front end](../../examples/kl1_v04/fast16_runner.py) · [Runner and operator contract](../../examples/kl1_v04/README.md)

An independent guarded execution of the selected sibling recipe completed three greedy requests. The median request was 592.378 ms and decode ran at 15.752 tok/s. All 18 full-logit arrays passed the independent FP64 gate, with maximum relative L2 of 0.000569. Physical tasks were 20,556 on PD0 and 3,132 on PD1. This new execution reused the same prompt and was kept outside calibration. Its receipt binds the selected decision and provider. [Holdout evidence](fast16-holdout.json)

```sh
python3 -IB examples/kl1_v04/fast16_review.py --recorded docs/research/fast16-holdout.json \
  --calibration docs/research/fast16-topology.json
```
