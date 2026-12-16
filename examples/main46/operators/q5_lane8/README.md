# Q5_K lane-ordered W8 and GDN boundary research

The published kernel sources implement the AVX2 Q5_K dot-product order:
eight FP32 streams accumulated by FMA across K256 blocks, the original
horizontal reduction tree, and an independent minimum-term stream.
Each K256 lane groups the corresponding K4 from eight K32 groups.
At load time a Q5 digit times its original K32 scale is split at radix
16 into two signed-W8-compatible planes. The low and high integer
partials are reconstructed in FP32. The maximal integer magnitude
7,936,992 is within the exact binary32 integer range.

## Four-launch projection

All pointers reference distinct views in one owner and one PD. Use
256-byte aligned views and validate each aperture. The host pack helper
takes exact GGUF-row Q5_K blocks (176 bytes per K256) and fills two
K*N byte planes and N*(K/256)*16 bytes of original headers. Only
K2048 N12288 and K4096 N2048 are registered by this source.

1. CL 4x16 encode (x_f32, q, aux, K, N).
2. SDNN 4x8 stock raw-dot (Plo, Wlo, q, K, N).
3. SDNN 4x8 stock raw-dot (Phi, Whi, q, K, N).
4. CL 4x16 fold (Plo, Phi, headers, aux, y_f32, K, N).

Each P plane is FP32 [N/32, K/256, 8, 32]. Aux contains K256 gains,
then natural-order K32 signed sums, then zero padding to 64 bytes. The
gathered activation has 32 identical physical rows per K32. Wait after
the four commands. Weight and P storage are twice those of the
single-plane W8 path. The independent GDN recurrent CMAC and canonical RMS
kernels keep their corresponding existing six-argument ABIs. Their C++
helper preserves round-to-nearest on the demonstrated normal FP32 range
under the KL1 FTZ contract.

## Build and test

Run bash test.sh from this directory with GCC, C++17 and UBSan. This test
generates local synthetic raw blocks and activation vectors, checks
three activation streams, every split and reconstructed integer
partial, and each output against an independent FP32 reference.
No model, runtime, device or network is used.

Build the KL1 images with bash /src/build.sh in an offline Linux build
container with this directory at /src, an empty writable /out, and
the matching SDK archive mounted read-only at /pkg/sdk.tgz.
The helper checks the SDK identity. The two builds compare ELF, raw
image and LLVM IR. The SDK itself, built payloads, private samples,
main controller configuration and deployment assets are excluded.

The projection is a research candidate. Host success and static image
admission do not imply complete-graph numerical or performance acceptance.
The registered layout is separate from the normal10 fused W13 layout.
The reused stock W8 schedule is derived from KunlunK200 community Q6
on-chip and carries LICENSE.upstream.
