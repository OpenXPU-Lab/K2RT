# Planning across providers and physical domains

The [operator registry](../../compiler/portfolio.py) keys a region by operations, semantic hashes, logical shapes, types, input and output representations, hardware, arithmetic and an evidence digest. A framework can lower the resulting bindings without deciding which domain owns a tensor. Each provider remains responsible for proving image admission, numeric accuracy and ownership. A profile digest protects identity when checked against a separately trusted value. It cannot establish correctness by itself.

## Two levels of choice

* For a sequence, search over positions and physical representations. A fused offer may cover several operations. A conversion or migration has a positive measured cost and must identify the boundary value. Each peak covers all live-through state and scratch at that region. Solve for setup plus the requested count times the upper median. When comparing several arithmetic contracts the path retains one contract throughout. Combining them needs its own validated recipe.
* For a DAG, [rank by downstream work](../../compiler/dispatch.py), propagate availability times and keep several candidate placements. A transfer uses a named resource and makes a replica available only at completion. An independent link can prefetch while an unrelated engine is occupied. If resources contend, give their bindings a shared engine name. Each plan conservatively charges all leased bytes through retirement. The dependency join keeps non-dominated transfer choices until all inputs are placed. The bounded search can miss a feasible plan or the fastest plan.
* Engine names, queue availability and capacity vectors have no fixed domain count. The KL1 execution adapters still validate one physical card and its actual grants. Queue observations can inform the next unsent plan. Running commands stay under the submitting owner. A predicted timestamp never permits reuse or release.
* The [request comparison](portfolio-compare.md) submits six measured whole-graph candidates to this same registry. The [torch.export adapter](../../compiler/platform/portfolio_routes.py) retains its existing profile and two-order checks. Other fixtures can supply their own region definitions. Service throughput, W8A16, different precisions and partial operators are ineligible substitutes for a whole request without matching evidence.

## What ran

One K200 executed a mixed Q4_0/Q8_0 resident fan-out with one row, K and N drawn from 2,048 and 6,144, and eight distinct outputs. Each K32 test block uses two seeded positions. This is a sparse-valued correctness fixture in dense packed storage. Both domains receive the required immutable weights and inputs before timing. The results are distributed. There is no gather or measured host input stage here.

| Replay | Launches | Waits | Median submit through completion |
| --- | ---: | ---: | ---: |
| Alternating placement | 16 | 2 | 4.963 ms |
| Historical costs, same kernels | 16 | 2 | 3.867 ms |
| Same placement, reuse encoded activations | 12 | 2 | 3.072 ms |
| Automatically selected graph, independent window | 12 | 2 | 3.072 ms |

[Per-shape inputs](dispatch16.json) came from both domains. The [three-way run](dispatch16-fit.json) used ABC CBA three times, six samples per arm. All eight outputs were poisoned before each execution, then compared against the previously verified packed projection hashes. Guards, activation bytes, status records, launch counts and idle masks were checked outside the interval. The owner reported no timed transfers. The observed task counts were 132 on each domain. The 4.001 ms forecast is for the unshared schedule. Single-projection histories include completion, so their sum can overcharge synchronization.

The first width-256 search cost 5.798 ms. A width-four search in a separate process recovered the same placements in 0.727 ms. Including history parsing, identity checks and selection took 3.817 ms in that run. The [second window](dispatch16-check.json) allocated only the selected route, with page-rounded example arenas of 65,798,144 and 44,826,624 bytes. Twelve replays issued 72 tasks per domain. Static planning belongs outside the repeated execution interval. The numbers exclude asset preparation and illustrate why small one-shot graphs can prefer existing plans. A new deployment should measure the full cold path too.

The public [runner](../../examples/reuse13/dispatch16.py) uses native graph replay. Under an exclusive hardware lease supply the admitted stream16 images, current grants and matching native library. Use the same authorized inputs as [stream16](../../tensor/kl1_stream16/README.md). Omit the fit argument to collect the three controls.

```sh
python3 -B -m unittest compiler.test_dispatch compiler.test_portfolio
python3 -B -m examples.reuse13.dispatch16 --native "$LIB" --native-sha256 "$LIB_SHA" \
  --grants "$GRANTS" --images "$IMAGES" --history docs/research/dispatch16.json \
  --fit docs/research/dispatch16-fit.json
```

## Design evidence and limits

[StarPU's scheduling analysis, sections 3.1–3.2](https://dept-info.labri.fr/~thibault/hdr.pdf#page=43) distinguishes static HEFT ranking from online decisions on dependency-ready tasks. Minimum completion time accounts for queued work. DMDA adds data transfer costs, DMDAS gives priority to newly eligible work, and [DMDAR](https://citeseerx.ist.psu.edu/document?doi=b3c95a01e9c0c268ff721c24415e3ac84afd1529&repid=rep1&type=pdf#page=76) favors tasks with data already available. K2RT uses a static rank and explicit replica times. Its [resident queue](../../runtime/scheduler/resident_queue.py) separately dispatches requests to free owners. Dynamic task stealing inside submitted graphs is unsupported. Multi-input migration, modeled overlap, memory contention and four-domain tests have host evidence only. The measured fan-out tests initial placement and reuse.

The separation of eligibility, workspace and measured algorithm choice follows [cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulalgogetheuristic) and [hipBLASLt](https://rocm.docs.amd.com/projects/hipBLASLt/en/develop/reference/ext-reference.html). [CUTLASS collectives](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html) inform the operator versus pipeline split. [Triton autotune keys](https://triton-lang.org/main/python-api/generated/triton.autotune.html) motivate separating shape and layout histories. [CUDA graph replay](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) motivates amortizing preparation. K2RT reuses its existing native command ABI, MAC, paired encoder and packing implementations. These design references imply no CUDA binary compatibility or device-side scheduling on KL1.
