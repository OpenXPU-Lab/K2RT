# MAIN46 GDN normal10 weight supplement

Install this directory in `examples/main46/native/normal10` alongside the
existing `native/weights` and `operators/w13_radix4` assets. It contains source
only. Keep generated planes, source models, and extracted tensors in private
storage.

In the installed directory, build the CPU packer and generate a new sparse
directory from the original indexed GGUF.

```sh
R4=../../operators/w13_radix4
g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared \
  "$R4/pack.cpp" "$R4/normal.cpp" -o /tmp/normal10.so
python3 -B pack_normal10.py --model "$GGUF" --library /tmp/normal10.so \
  --base-manifest ../weights/expected.json --output "$DEST"
```

For the private joint provider, point `--source-index` to
`full/weights/source-index.json` and `--base-manifest` to the existing packed
tree's `manifest.json`. For an extracted fixture, replace `--model` with
`--raw-dir "$RAW"`. The expected source files in that directory are
`qkvz-lXX/raw.q5_k` and `out-lXX/raw.q5_k`; their sizes and SHA-256 must match
the index and Dense14 evidence. The input GGUF mode checks file size, magic,
indexed tensor ranges, each tensor SHA, and file identity across the read.
It reads only the 30 selected ranges.

The output contains `manifest.json` and 60 regions across affected layer
directories. Every layer is present in the manifest. Front projections supply
`lXX/r4fw.bin` and `lXX/r4fm_normal10.bin` for 14 layers. Back projections
supply `lXX/r4bw.bin` and `lXX/r4bm_normal10.bin` for 16 layers. Unlisted
planes come from the existing packed tree. The sparse tree occupies 554,958,848
bytes plus its manifest. The script keeps one matrix and its temporary buffers
in memory and publishes the directory after all checks pass. Use a dedicated
destination that does not exist and keep packers from sharing that destination.

Use `--contract-only` with the same index, base manifest and evidence to emit
the expected manifest without a model or a shared library. For the confirmed
MAIN46 and Dense14 inputs, both the expected and generated manifests have
SHA-256 `fbd9024c560e2c6715d0dc9646cc404797c521857d6a8e28431ac1dd13281c58`.
The generated planes must independently hash to the corresponding records.
