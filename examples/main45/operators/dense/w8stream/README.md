# Q8_0 W8 stream owner

`k2rt44_q8_0_w8_stream_m1_v1` borrows the owner's MAIN41 17-argument Native session. The two handles are bound to [images.csv](images.csv), SHA-256 `6ec15179808fc45d7119f9e308cc50d38034be048286a78de3e9efeb4f20f402`. Both launches are validated before submitting CL `(x,q,as,K)` and SDNN `(y,w,q,K,Npad,d,as)`, followed by one wait. The endpoint creates no allocations or images, and the successful counter delta contains two launches, one wait and zero transfers. [Public ABI](owner.h)

AS is a private **F16** buffer with 32 bit-identical half values for each K32 group. The CL encoder copies the input block's original half bits. The stream SDNN widens the expanded values on ingress. The prior compact **F32** AS layout, loader manifest and numeric contract are incompatible with this endpoint. Even a F32 view with the new capacity is rejected before acquiring the lease. W and D are unchanged bitstreams produced by the shared [W8 K32 pack](../w8k32/pack.h).

## Views and shapes

Let G = K/32, T = Npad/32 and XB = `align64(34 × G)`. The slots have the following exact order and metadata. All sizes and strides are bytes.

| Name | Dtype | Layout | Dims | Byte strides | Bytes | Access |
| --- | --- | --- | --- | --- | ---: | --- |
| x | Q8_0 | `k2rt.q8_0.row-pad64.v1` | 1, G | XB, 34 | XB | READ |
| w | I8 | `k2rt.w8.n32k32.i8.v1` | T, G, 32, 32 | 1024G, 1024, 32, 1 | Npad×K | READ |
| d | F16 | `k2rt.w8.n32k32.scales.v1` | T, G, 32 | 64G, 64, 2 | Npad×G×2 | READ |
| q | I8 | `k2rt.w8.k32.broadcast32.v1` | G, 32, 32 | 1024, 32, 1 | 1024G | WRITE |
| as | F16 | `k2rt.w8.k32.gain-expanded-f16.v1` | G, 32 | 64, 2 | 64G | WRITE |
| y | F32 | `row_major.v1` | 1, N | 4Npad, 4 | 4Npad | WRITE |

| K | Logical N | Physical Npad | AS bytes | Evidence |
| ---: | ---: | ---: | ---: | --- |
| 8192 | 260 | 288 | 16384 | Device-proven HC down |
| 256 | 8192 | 8192 | 512 | Device-proven HC up |
| 2048 | 1024 | 1024 | 4096 | Device-proven combined gate/up |
| 512 | 2048 | 2048 | 1024 | Device-proven shared down |
| 2048 | 512 | 512 | 4096 | Image branch and ABI mock coverage, awaiting device validation |

The HC down pack zero-fills 28 W/D rows and reserves 288 physical F32 Y words. The graph consumes the leading 260 logical rows after the owner has applied the established positive-zero tail check. Views must use the same PD with HBM and at least 256-byte alignment. The owner checks the pinned image handles, live ranges and write IDs, finite Q8_0/F16 values and disjoint physical ranges. It reserves Q, AS and Y before validation. On success it publishes only Y. On a failure after acquiring the lease, the endpoint marks retirement and invokes the failure callback.

## Integration

Copy this directory to `tensor/kl1_dense_m1/w8stream/`. Keep the parent Dense41 headers and the sibling W8 K32 pack. Link `../w8k32/pack.cpp` once if the application needs a pack implementation.

Run `bash build.sh PROVIDER17_SOURCE_ROOT NEW_OUT` to build the static owner archive twice and exercise O0/O3 UBSan mocks. Run `python3 verify_images.py IMAGE_DIR` to verify the exact two ELF, raw and zero-padded loader identities. The original frozen loader files use their admitted 64-byte alignment. Preserve LF bytes in images.csv.
