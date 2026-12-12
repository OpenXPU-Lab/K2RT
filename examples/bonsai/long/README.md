# Bonsai 27B 的 Q8 分页注意力与前缀重用

输入模型仅限 Ternary-Bonsai-2.5-27B PTQ1_0。固定 GGUF SHA-256 为 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`。要求与库匹配的头文件和实际目录。模型二进制与权重缓存由现场保管。

## 真实图接入

`run.cpp` 用同一模型的 tokenizer，读前 N 个真实 token。每个 chunk 显式提交连续绝对位置与全部 logits 行，解码逐个提交，EOG 早停另计失败。生成 4 个内容 token 只做 3 次额外 forward。输入、输出、内容字节和每步 248320 元完整词表落盘。同步计时含逐项核对、取样和 token 转字节，冷次包含快照，复用次包含恢复；模型加载和分词在初始化计时里。无吞吐优化结论。

`native` 使用原生 CPU Flash Attention。`cpu` 只注册 CPU 后端。GGML 负责在 CPU 上写入原生 Q8_0 K/V，每 32 个数 34 B。K2RT 用借用式 256 行页表指向已有的这些字节，页间可以不连续。本适配器实际使用同一连续 KV 分配上的视图，单会话单序列。每次原生 Flash Attention 完成后，调度器同步回调校验 16 层、24 个查询头、4 个 KV 头、头宽 256、完整因果 mask 以及全部非填充位置。K2RT 对每个 query 从第一个位置起跨页做 Q8 点积和 FP32 在线 softmax，使用 GGML 的量化和点积原语。每个结果与同一输入的原生输出逐项比对，绝对差上限为 0.0005 × (1 + |参考|)。随后把 K2RT 结果写回图，继续真实的门控、FFN、输出头与 greedy。此诊断路径支付两次注意力成本，不能作为性能验收。原生独立进程用于评估注意力变化后的完整生成差异。

在预定 prefix 处用 PARTIAL_ONLY 保存 48 层 FP32 GDN 矩阵与卷积状态，预期净载荷 156893184 B。第一次生成后先恢复该状态，再删除旧后缀并截断页表。重用同一输入前缀重新执行剩余部分，四个完整词表必须逐位相同。当前只支持同进程同会话的固定前缀。没有跨模型或跨租户共享。

## 分级入口

```sh
python3 -B examples/bonsai/long/stages.py "$CATALOG" "$NEW_STAGE_DIR"
g++ -std=c++17 -O2 runtime/kv_cache/test.cpp -o "$OUT/kv-test"
"$OUT/kv-test"
bash examples/bonsai/long/cpu.sh "$NEW_BUILD" "$NEW_RUN" 16 8 8 cpu
python3 -B examples/bonsai/long/verify.py "$NEW_RUN" 16 4 8 8 cpu
```

`NEW_BUILD` 需指向使用者另行构建并核验的独立 llama-prism 0.27 CPU 运行目录。该配置须通过依赖核验，发现传递 SDK 依赖时停止。旧 `build.sh` 对应 R3 0.28 环境，用于复核传递依赖检查的首次失败。设备测试须另行核验依赖与任务计数。

生成的 journal.txt 是原创虚构野外观察记录。固定种子共 3800 条，文件字节数不能替代 tokenizer 计数。`plan.json` 给出各级 N、chunk、prefix 和容量。在已核实的 CPU 环境下按每一行新建输出目录后，直接将 N、context、prefix 传给二进制。先对 16 和 256 做真实小样，后续逐级从 512 到 200000。每次先核对上一阶段全词表、样本和计时，再根据现场预算决定是否扩展。

```sh
"$BUILD/bonsai" "$MODEL" "$NEW_STAGE_DIR/journal.txt" "$N" 4 "$CAP" 128 "$PREFIX" "$NEW_RUN" cpu
python3 -B examples/bonsai/long/verify.py "$NEW_RUN" "$N" 4 128 "$PREFIX" cpu
```

`r3` 仅作为兼容旧投影与 FFN 的候选入口。它需要已单独准入的 R3 v1 环境、只读缓存及双 PD 健康、锁和外部运行审计，且限制整块 128 和 N1。不可设置旧 ATTN_CUSTOM、ATTN_XDNN、ATTN_SKIP_CPU_FLASH 或 DECODE_FAST_V8B_T。旧定制前填只传本块 Q、K、V，缺少历史，不能验证多块注意力。整块模式可用 N=200064、prefix=199936、cap=200192，留 128 个槽用于输出。旧版 R3 的 F16 KV 参考不能替代这个 Q8_0 验收。没有使用 PD1 v2 或新的设备镜像。
