# KL1 paged FP32 attention

`k2rt_paged13` runs on the CL engine at PC 0 with four clusters and
sixteen cores per cluster. It computes scaled dot-product attention for
1–32 queries over one shared KV cache of 1–16,384 logical tokens. Each head
uses 32 FP32 elements. The kernel accepts 1–4 query heads, equal query and
KV head counts, one shared KV head, or four query heads with two KV heads.

## Launch ABI

The arguments are five 64-bit pointers `Q, K, V, meta, Y`, followed by six
U32 scalars `queries, heads, kv_heads, context, pool_pages, paged`.
All views are disjoint, 64-byte aligned and contained within individual
4 GiB apertures of 36-bit global memory. The caller supplies the views and
their validated extents.

| View | Little-endian physical layout |
| --- | --- |
| `Q, Y` | `[queries][4][32]` FP32 |
| `K, V` | `[kv_heads][pool_pages][16][32]` FP32 |
| `meta` | 32 U32 prefix lengths, followed by one U32 identifier per logical page, with the table padded to a 64-byte multiple |

`pool_pages` ranges from `ceil(context/16)` to 2,048. For `paged=1`, a table
entry selects the physical slot in each KV head's device-resident pool.
Slots can appear in any order and gaps are allowed. The caller can share
read-only slots by repeating an identifier. For `paged=0`, logical page
`p` uses slot `p`, so each KV head spans a contiguous token range.
Both modes have identical tensor layouts and perform the same arithmetic
in logical-token order.

Each query row supplies its own visible length `L`, including zero, and
attends to tokens `[0,L)`. Set `L` to the query's absolute position plus
one for causal attention. The same page table serves all query rows in a
launch. The last visible physical tile may contain 1–8 tokens. The worker
loads only visible tokens and writes positive zero for fully masked queries
and inactive heads. A visible length above `context`, a selected slot
outside the pool, or a non-finite input or a magnitude above 16 in a used
query, key or value produces canonical quiet NaN in the affected head.
Out-of-range launch scalars or invalid pointer apertures cause an early
return. Query or cache data outside the visible prefix may contain any bits.

Each worker reads page identifiers in aligned batches of sixteen, then
evaluates up to eight rows at a time using online FP32 softmax. Scores use
`1/sqrt(32)` scaling. Running maximum, denominator and weighted-sum vectors
reside in local memory, and the kernel writes one output head per DMA.
The two layouts use the same FP32 arithmetic, page partition and mask.

## Offline proof

Bind the checkout read-only at `/src`, the separately obtained, pinned KL1
toolchain archive read-only at `/pkg/sdk.tgz` and an empty output directory
at `/out` in a disconnected Linux container with Bash and Python 3.10+.
[Shared KL1 build script](../../tools/kl1/build_kernel.sh)

```sh
bash /src/tensor/kl1_paged13/build.sh
# Run from the checkout with both build directories available.
python3 -B -m tensor.kl1_paged13.proof /path/to/out --max-context
```

The proof requires matching independent builds and checks the linked
instruction words, branch range, CL instruction capacity and stack
frame. It replays the linked image, verifies all transfers against the
physical page and mask schedule, checks LM bounds and DMA fences, and
compares against direct binary64 softmax. The qualification fixtures use
a 3e-5 absolute tolerance with exact zero and NaN checks, and paired
layouts must give identical FP32 bytes. The optional long proof exercises
4,096 and 16,384 visible tokens.

The host example generates fixtures, runs the operator and replays recorded
device readbacks. [Native paged attention example](../../examples/paged13/README.md)
