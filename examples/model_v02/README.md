# K2RT v0.2 离线模型执行

模型入口从只读 GGUF 映射所需张量，并构建 `compiler.v02` 可降低和执行的图。已验证的权重文件为 `MiniCPM5-2B-Q8_0.gguf`。该文件的 GGUF 自报 `MiniCPM5 2.6B`、架构 `llama`、42 层。文件长度 2,679,710,688 B，SHA-256 为 `c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078`。权重由调用者提供。

在 K2RT 源码目录执行，使用安装了 NumPy 的 Python。

```bash
export OPENBLAS_NUM_THREADS=4
python3 -B -m examples.model_v02.replay /path/to/model.gguf /path/to/new-run \
  --expect-sha256 c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078
```

默认使用随附的 28 个冻结 ID，生成上限为六个 token。`--tokens 130072 8448 220 --new 2` 可指定短请求，`--fixture /path/to/prompt.json` 可指定带 `prompt` 整数数组的输入。`--chunks 7 8 13` 在相同提示上跑分块前填。`--no-fuse` 生成未融合执行。`--oracle` 运行同一 GGUF 的直接 FP64 数学参考。各次运行需使用新的输出路径。

`run.json` 记录完整输入 ID、自然生成 ID、次序、实际缓存长度及计划身份。每次调用的 NPZ 含完整词表 logits、每层残差和第 0 层 K/V。模型图导入器提供 `Checkpoint`、`build_graph` 和 `Decoder`。`build_graph(checkpoint, block=0)` 输出可交给相同编译器的完整 Transformer block。全图支持 Q8_0 和稠密 F32/F16/BF16 权重布局、嵌入、RMSNorm、可选投影偏置、相邻配对 RoPE、GQA、因果 softmax、SwiGLU、残差、最终 RMSNorm、词表投影和显式 KV 状态。实际完整验收模型包含 16 个查询头、2 个 KV 头和 130,560 个输出类别。完整模型入口接收 token IDs。

KV 状态使用宿主 FP32 张量。调用完成时才提交新状态。预填末尾的第 0 层真实 KV 可作为分页接口输入，产物 `prefill-layer0-kv.json` 说明形状、字节序、位置和 token 身份。当前稠密模型执行器按当前序列长度物化 attention 和缓存张量。已核验实际上下文是 33 个已计算位置。GGUF 中的 131,072 是模型配置上限。

## 双域 Mock 连续解码

`MockConversation` 在冻结层划分的两个 CPU-backed Mock 地址空间中复用权重和请求 KV。该入口验证整图的 28 行前填及三次连续单 token 解码，并交错一个 3 行提示的独立请求。传输收据区分常量上传、当前输入、域间宿主中转和独立的诊断回读。Mock 权重全量驻留占用约 2.67 GB 宿主分配，此外需要 GGUF 映射和计算空间。

```bash
python3 -B -m examples.model_v02.continuation /path/to/model.gguf /path/to/new-continuation
python3 -B -m unittest -v compiler.v02.test_conversation
```

对照独立 CPU 运行可使用下列入口。完整运行使用默认冻结提示和至少四个新 token。短运行使用 `--tokens 130072 8448 220 --new 2`。审计复算每个 Mock 张量移动、诊断 D2H 和释放后的累计计数。跨图对照保存全部词表及第 0 层 KV 的数值误差。

```bash
python3 -B -m examples.model_v02.continuation_audit /path/to/new-continuation \
  /path/to/full-cpu-replay /path/to/short-cpu-replay /path/to/independent-audit.json
```

## 独立参考

`oracle.py` 使用同一份经核对的张量目录，独立完成 FP64 Q8_0 解包、投影、复数旋转及按查询头计算 attention。`llama_reference.cpp` 使用上游 llama.cpp 公共 API 和 CPU backend，接受相同的冻结 token。复验使用源码身份 `792fcf4e7501972b595d3aeeb85153f9926f6aef`，本地源码归档 SHA-256 为 `5f8278fe67d0a2a185d0b0f439d5b1b6d64254b64131a042285717b5796b4d75`。

```bash
upstream=/path/to/llama-source
build=/path/to/llama-build
cmake -S "$upstream" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=OFF -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=ON \
  -DGGML_RPC=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build "$build" -j 6 --target llama
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$upstream/include" -I"$upstream/ggml/include" \
  examples/model_v02/llama_reference.cpp -L"$build/bin" -lllama -lggml -lggml-base \
  -o "$build/llama-reference"
export LD_LIBRARY_PATH="$build/bin"
sha256sum /path/to/model.gguf "$build/llama-reference" "$build/bin/libllama.so" \
  "$build/bin/libggml.so" "$build/bin/libggml-base.so" "$build/bin/libggml-cpu.so" > /path/to/reference.sha256
"$build/llama-reference" /path/to/model.gguf /path/to/llama-cpu 6 4 \
  130072 8448 220 4863 1066 1867 15008 12778 10744 9691 1420 1671 7993 67650 \
  59957 2340 14177 3401 396 130073 220 130072 130071 220 8 130063 9 130063
python3 -B -m examples.model_v02.audit /path/to/run /path/to/oracle /path/to/llama-cpu \
  /path/to/differential.json --llama-identity /path/to/reference.sha256
```

上游 Q8_0 CPU 投影会动态量化激活。本模型图用 FP32 激活乘解包的权重。差分按相同已提交历史比较，并分别保存两种参考的整词表误差、逐层误差、Top 5 和自然生成。`q8_differential.py` 单独在同一捕获 RMSNorm 输入上对照 FP32 与动态 Q8_0 激活的第 0 层投影。

## 真实稀疏专家片段

`moe_replay.py` 可将历史 Qwen 第 0 层八个已选专家的原 IQ 权重、真实激活和路由分数交给同一编译器，逐专家编译 gate、up、SwiGLU、down 和按槽归并。已捕获的是 Top-K 之后的专家 ID 与权重。IQ 投影在 Linux x86-64 使用既有 `tensor/iq_grouped` CPU 库。代码支持一行捕获以及将它重复七次的多行调度对照。

```bash
bash tensor/iq_grouped/build.sh /path/to/pinned/ggml-common.h /path/to/iq-build
python3 -B -m examples.model_v02.moe_replay /path/to/expert-fixture-01 \
  /path/to/iq-build/libk2rt_iq_grouped.so /path/to/new-expert-run
```

本入口的已核范围是捕获专家子图。整 Qwen MoE 主模型及全专家路由前 logits 尚无本轮证据。模型 CPU 执行、Mock 地址空间执行和 KL1 设备目标验证分别取证。
