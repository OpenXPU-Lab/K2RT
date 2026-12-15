# Additional M1 stages

These are offline CL kernels with paired builds. Integration requires an owner wrapper, independent device accuracy and full timing. [builds.csv](builds.csv) records the linked ELF, raw image, 64-byte padded upload and local frame size. Use tools/kl1/build_kernel.sh at the project root with the same SDK as the dense kernels. Call build_kl1 with the listed symbol, source path, output stem and project include path. Set -DHC_OP=1 for hc_pre and -DHC_OP=2 for hc_bridge. Use separate empty a and b build directories. All three use four clusters and sixteen workers each, ELF symbol offset 4 and loader PC zero. Require 256 B aligned owner views, valid non-overlapping ranges, read/write identity and fresh outputs. Do not publish untouched or invalid buffers.

## GDN convolution

`k2rt42_gdn_conv_m1(old, row, taps, next, y, status, 8192, 4)` uses six pointer arguments followed by two U32 values. Old and next each hold 8192 consecutive F32 triples, one per channel in oldest-to-newest order. The new QKV row and raw output are 32768 B each. Taps are 8192 sets of four consecutive F32 values. The status buffer contains 64 records of 16 U32 words. Clear it before launch. Wait and require every record to contain one followed by fifteen zeros. A two indicates invalid data. Keep old history and recurrent state intact on failure.

Three real decode positions on the host matched 24576 raw outputs and 73728 history words from an independent reconstruction. The raw and history tensors were reconstructed from real inputs. After CPU SiLU and Q/K normalization the downstream QKV matched graph captures. Each call reads 262144 B and writes 135168 B including status. Charge initialization, status readback, normalization and state publication in a graph trial.

## HC mixer

Use the existing Q8_0 HC down operator with the normalized and encoded input. Follow it with these stages and the existing Q8_0 up projection. All pointers precede the final two U32 values.

1. `k2rt42_hc_bridge_m1(down, q8, inject, 256, 4)` reads 272 F32 words with 12 positive-zero pads. The first 256 scaled values pass through SiLU and become eight Q8_0 blocks in a 320 B packet. Inject contains the remaining four scaled values and twelve zeros. The scale is 0.25. Only worker zero computes this bridge.
2. Up consumes the packet and yields 8192 F32 gate values.
3. `k2rt42_hc_pre_m1(xn, gate, y, 2048, 4)` reads four normalized streams and four gate streams, 32768 B each. It writes 2048 F32 values after summing the sigmoid-gated streams and multiplying by 0.25.

Restrict input magnitudes to at most 65536 and nonzero SiLU block peaks to at least 2^-32. Reject nonfinite outputs and invalid padding before publication. Gate, Q8 packet and injection are separate allocations or disjoint views. POST and injection consumption remain with the graph. Three real layer-one positions passed the host chain with exact ordered intermediate outputs including 960 Q8 bytes and 24576 up words. PRE differs from the captured graph by at most 4.76837e-7 absolute and 8.082e-8 relative L2. Each four-stage chain reads 4726336 B and writes 42432 B in host DMA simulation.
