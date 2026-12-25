# Packed IQ host arithmetic

Build the host replay as one C++17 translation unit from host.cpp, with
IEEE binary32, round-to-nearest, contraction off, no reassociation and no
FTZ/DAZ. The private iq5_host_v2 symbol is for CPU verification only.
The caller authenticates and pins disjoint immutable grid, original weight
and Q8_K spans. Pass either GGUF row order or the reversible N32 layout
from compiler.kl1_iq_stripe. Keep Q8_K scales live through the last fold.
Decode, dot and fold are synchronous. No native launches are registered.

The optional wsd43.cpp is a separate translation unit for the original
IQ3_S K2048/N512 Gate and Up and K512/N2048 Down views. The source carries
its ggml grid provenance and MIT notice. Preserve both and the repository
license when redistributing it. Its fixed ABI and offsets apply only to
these projections. The raw N32 reader uses 110-byte IQ3_S blocks directly.

Host reproduction covers the scalar
oracle, stripe scratch, independent Down comparison and Top8 chain.
Compile either host.cpp here or its example entry point once per library.

Keep the [source attribution and component notices](../THIRD_PARTY_NOTICES.md)
with this code.
