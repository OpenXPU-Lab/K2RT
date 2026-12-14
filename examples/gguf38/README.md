# Full GGUF inference on KL1

The upstream and routed builds use the same tokenizer, llama.cpp graph, KV cache, attention, normalization, RoPE, Q4 kernels and sampler. The routed build inserts the K2RT projection selector and scheduler audit into that graph. It borrows the community backend's existing stream, activation leases and resident weight objects. No second model allocation or per-layer Python dispatch is required. This is a **mixed** backend with declared host operations. It does not certify device-only inference or transfer ownership of the allocator to the K2RT Rust runtime.

## Build from pinned sources

Use a Linux x86-64 host with GCC 12, CMake, Ninja, Git, Python 3.10+ and the external [KunlunK200 dependencies](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/THIRD_PARTY.md). Set `XRE` to the XRE 4.33 root with lib64, `XDNN` to the September 2022 KL1 package with so, and `XTDK_DIR` to native XTDK 2.7.98.2. SDKs, models and executable images are not distributed here. Use an existing compatible driver. Run from the K2RT root, with new build directories.

```bash
git clone --no-checkout https://github.com/UnagiDojyou/kunlunK200_lib.git sources/lib
git clone --no-checkout https://github.com/UnagiDojyou/kunlunK200_llama.cpp.git sources/llama
export CC=gcc-12 CXX=g++-12
bash examples/gguf38/build.sh sources original upstream
bash examples/gguf38/build.sh sources integrated route
```

Both builds export the exact commits with git archive. The compiler checks the installed device programs and entry symbols against the pinned inventory and checks the linked instructions before building the host runner. A new toolchain producing different bytes needs separate review.

## Generate text

Use a machine with an exclusive K200 test window. Keep each installation's libraries paired with its executable. Supply your own authorized GGUF. The example below uses [TinyLlama Chat v1.0 Q4_0](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/52e7645ba7c309695bec7ac98f4f005b139cf465).

```bash
model="$PWD/tinyllama-1.1b-chat-v1.0.Q4_0.gguf"
sha=da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556
run_gguf() {
    local prefix="$PWD/$1/prefix" arm="$2" output="$3"
    LD_LIBRARY_PATH="$prefix/lib:$XRE/lib64:$XDNN/so" \
    python3 -IB examples/gguf38/smoke.py --smoke "$prefix/bin/kunlun-llm-smoke" \
      --bridge "$arm" --model "$model" --model-sha256 "$sha" \
      --mode mixed --pd 0 --prompt "The capital of France is" --positions 16 \
      --output "$output" --strict-q4 --q6 k200 --save-logits
}
run_gguf original off audit-upstream
run_gguf integrated route audit-routed
```

For the [Llama 2 base 7B Q4_0 file](https://huggingface.co/TheBloke/Llama-2-7B-GGUF/tree/4407fb24384711513820563c90dc113e30fc682e) use the applicable Meta license and SHA-256 `78b8f9777dd620ad29cd2cffb6653b17fa8a5b1fddc1b8821180d60eedd24d48`. Both files have a Q6_K vocabulary projection. The Q4 requirement targets weight matrix products and does not describe the whole network. Unknown shapes are not automatically admitted. Use the same GGUF and input IDs for comparisons. Generated IDs can diverge from CPU llama.cpp because activation quantization and reduction order differ. Compare logits only while the preceding tokens are identical.

The process writes generated text to stdout and keeps request evidence in a fresh output directory. The upstream placement callback synchronizes nodes, so its separate diagnostic run is excluded from throughput. Prompt speed counts all prompt tokens. Decode speed counts subsequent model steps and excludes the first generated token, loading, printing and diagnostic dumps. Process wall time includes loading. A pure CPU reference uses `--mode cpu --bridge off` without the device placement assertions.
