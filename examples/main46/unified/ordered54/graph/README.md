# MAIN46 joint graph M32 overlay

Pair this graph with the joint Native17 library that supports M32 on every offloaded IQ3_S layer and PD. The ABI remains `k2rt46_top8_rows_v1`; the graph sends a single call per tensor and preserves the existing 4096-row bound and single-row entry. The GDN and HC wiring comes from the pinned joint graph.

The overlay uses the public MAIN53 stable row selection inside successive 64-row tiles, including a partial final tile. It preserves each row's ordered Top8 and coefficient words and restores its output to the original ggml row after the provider validates all output values. The graph-side group counter traverses the full callback and can count a 32-row group that spans a packing-tile boundary. The runtime emits one `K46 routes layer=L rows=R groups=G g4=A g8=B g16=C g32=D` line per callback, where `G=A+B+C+D`.

On Linux, run the isolated C++17 tests with `bash test.sh <MAIN53-graph-source-directory>`. No model or device libraries are needed.

To rebuild against the existing offline Linux graph toolchain, run:

```sh
python3 -B build.py \
  --base <hybrid39-source-and-build> --patch <MAIN42-graph> \
  --prior <MAIN43-diag> --prior45 <MAIN44-graph> \
  --joint <MAIN46-graph> --graph53 <MAIN53-graph-source-directory> \
  <new-output-name>
```

The script uses the already-installed `k2rt-language-jammy:20261211` image and read-only input mounts. It writes the build log, ELF hashes, linkage checks, and the graph library under this directory. To apply only the source overlay to a staged joint source checkout, use `python3 -B apply.py <source-root> <MAIN53-graph-source-directory>`; the input hashes are checked before patching.
