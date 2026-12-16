# FULL ordered QSA graph with M32 MoE

This overlay attaches MAIN54 to the existing FULL graph with 30 GDN layers, HC shared, and direct QSA with 128 selected slots and an ordered single wait per panel. Use its graph library with the M32-capable joint Native17 owner. The installed ggml CPU library and the row, GDN, shared and QSA ABI symbols are inherited from the FULL build.

The optional audit record is emitted for row callbacks with 2–64 rows after the graph verifies the actual packed IDs, coefficients and activation words against the original tensor rows:

```text
K53 layer=L rows=R verified=1 ids_order=<original ordered route bytes in hex> <packed-to-original row bytes in hex>
K46 routes layer=L rows=R groups=G g4=A g8=B g16=C g32=D
```

The first byte string contains eight ordered IDs for each original row. The second contains the original row index of each packed row. The native call receives the whole callback. Callbacks with more than 64 rows still run and emit the K46 aggregate.

For a fresh offline rebuild, provide the directories used by the existing ordered graph build plus the MAIN53 and MAIN54 graph source directories:

```sh
python3 -B build.py --base <full-upstream-source-and-build> --graph <MAIN42-graph> \
  --prior <MAIN43-diag> --prior45 <MAIN45-public-graph> --delivery <MAIN46-graph> \
  --hc <MAIN46-hc> --formal <FULL-ggml-cpu-bin> --qsa <MAIN46-qsaB> \
  --graph54 <MAIN54-graph-source> --graph53 <MAIN53-graph-source> <new-output-name>
```

For source-only integration, run `python3 -B apply_ordered.py <staged-root> <MAIN54-graph-source> <MAIN53-graph-source> <receipt-path>` after applying the existing FULL graph patch and before compiling. The output receipt contains before/after hashes for the staged source and accepts exactly the MoE row header and its two supporting headers as changes.

Run `python3 -B verify.py <FULL-graph02-output> <new-output-name>` to check the baseline identity, source delta, ABI and linkage. The C++17 packing tests remain in the MAIN54 graph source directory.
