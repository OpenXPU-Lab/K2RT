# MiniCPM5-2B 在 vLLM 0.25.1 的在线对照

对照使用 [历史 vllm-k200 独立插件](https://github.com/OpenXPU-Lab/.github/blob/main/research/historical-evidence.md)及其原 W8A16 ABI。候选在同一 vLLM CPU 服务中以 `K200_W8A16_LIB` 选择 K2RT adapter。K200 PD1 执行 W8A16 FC 和融合 SwiGLU。vLLM 保留调度、分词、embedding、norm、RoPE、attention、KV 与采样。两臂使用同一 MiniCPM5-2B 检查点、量化缓存、FP16 和最大 512 上下文。

## 真实请求结果

四臂按旧 ABI → K2RT → K2RT → 旧 ABI 运行。K2RT 普通 FC 使用 AVX/F16C 逐通道修正，融合 MLP 继续走设备链。独立复核器逐条重读 60 个原始 SSE 流，完整请求结束后两域回到空闲状态。

| 负载 | 旧 ABI 两次 | K2RT 两次 |
| --- | ---: | ---: |
| 英文单请求 128 token | 26.20 / 29.34 tok/s | 28.20 / 28.11 tok/s |
| 中文单请求 128 token | 29.08 / 29.07 tok/s | 28.02 / 27.91 tok/s |
| 八个独立并发请求，各 32 token | 149.90 / 147.31 tok/s | 141.44 / 143.51 tok/s |
| 并发 TPOT 中位数 | 50.26 / 51.07 ms | 52.73 / 52.44 ms |
| 过程 HBM 峰值 | 2,681,995,264 B | 3,825,205,248 B |

英文和中文单请求逐 token 相同。八个独立并发请求的完整序列多重集与按首 token 到达排序的序列均相同。同一旧 ABI 的两轮也发生客户端索引交换。在一条请求发出首 token 后再提交七项的受控波次，四臂 256 个输出 token 按请求索引逐项相同。单个同语言有序请求的第二次旧 ABI 运行有一条分歧。以上精度结论限于记录的请求和调度条件。 [汇总与计时分子分母](vllm14.json)

## 缩小设备预算与复用 scratch 租约

第二个四臂窗口比较同一旧 ABI 与启用 scratch 租约复用、配置 2688 MiB 的 K2RT。四臂共用同一经校验的只读本地模型和量化缓存。复核器核对 60 条 SSE，四臂都在 PD1 实际派发并正常退出。

| 负载 | 旧 ABI 两次 | K2RT 2688 MiB 两次 |
| --- | ---: | ---: |
| 英文单请求 128 token | 30.34 / 29.95 tok/s | 28.99 / 29.46 tok/s |
| 中文单请求 128 token | 30.23 / 30.13 tok/s | 29.19 / 29.10 tok/s |
| 八个独立并发请求，各 32 token | 152.68 / 150.91 tok/s | 147.62 / 148.82 tok/s |
| 八并发 TTFT 中位数 | 147.00 / 150.95 ms | 161.52 / 159.15 ms |
| 并发 TPOT 中位数 | 49.29 / 49.82 ms | 50.70 / 50.32 ms |
| 过程 HBM 峰值 | 2,681,995,264 B | 2,885,681,152 B |

两次候选和末次旧版相对首次旧版，独立并发各有 2/8 条在第一个 token 就偏离原客户端索引，有序同语言批各有 1/8 条发生首 token 差异。末次旧版与两次候选的有序同语言批均逐项一致。独立并发在两个候选之间也有 2/8 条索引差异。严格逐请求验收未通过，现有记录不足以把差异归因于 Provider。公开摘要可用 `python3 -IB tools/replay_vllm14.py --recorded docs/research/vllm14.json` 复算各组吞吐与相对首臂的差异数量。原始请求和完整事件流单独留存。

每个候选臂记录 50,794 次租约复用命中、259 次未命中及 23,606,016 B 复用区间峰值。相比上一窗口，K2RT 的 HBM 峰值减少 896 MiB。该窗口同时调整了预留预算和复用方式，吞吐差无法单独归因于租约复用。单请求、有序中英混合批与受控八路波次按索引逐 token 相同。独立八并发的完整序列多重集和首 token 到达次序相同。同语言有序批的旧 ABI 自复测也有一条差异。

每个进程组观测到四个 POSIX 共享内存名称，退出后现场无关联残留，也无新增待归属的共享内存名称。四臂的 Python resource tracker 均报告一个 semaphore 和两个 shared_memory 警告。受控退出与设备回收已验证，在线候选未观测到 adapter 的显式 owner close。

## 复现入口

在有权使用的独占设备窗口中，准备相同版本的 vLLM CPU、公开插件、SDK、模型与量化缓存。按 [MiniCPM adapter 说明](../../examples/minicpm/README.md) 构建共享库并核对动态链接。`VLLM_PLUGINS` 使用当前安装中指向 `vllm_k200_offload:register` 的 entry point 名称。两臂分别启动和退出。旧 ABI 与 K2RT 只需选择各自的 `K200_W8A16_LIB`，其余启动设置相同。

在启动 vLLM 的终端使用原发布入口。复现第二个窗口时，仅在 K2RT 臂额外设置 `K2RT_W8_ARENA_MIB=2688` 和 `K2RT_W8_REUSE_SCRATCH=1`，同时保留 `K2RT_W8_HOST_CORR=1`，采集时将 `--arm fast` 换成 `--arm reuse`。旧 ABI 使用 `ABI="$LEGACY_ABI"`，K2RT 使用 `ABI="$OUT/libk2rt-vllm.so"`。复现表格中的 K2RT 模式时，为该臂另外设置 `K2RT_W8_HOST_CORR=1`。

```sh
VLLM_PLUGINS="$VLLM_ENTRY" MODEL="$MODEL" PORT="$PORT" \
  K200_DEPS_DIR="$SDK" K200_OFFLOAD_QCACHE_DIR="$CACHE" \
  K200_W8A16_LIB="$ABI" bash "$PLUGIN_REPO/scripts/run_2b.sh"
```

每次采集使用单独的目录和运行标识。用原 launcher 提供的 loopback 服务先采集 A1 和 B1，再按 B2、A2 的顺序重复。候选可按实际配置使用 `--arm k2rt`、`--arm fast` 或 `--arm reuse`。

```sh
python3 -B examples/minicpm/client.py --port "$PORT" --pair test1 --run a1 \
  --arm control --out "$A1" --single-tokens 128 --verified-batches

python3 -B examples/minicpm/client.py --port "$PORT" --pair test1 --run b1 \
  --arm fast --out "$B1" --single-tokens 128 --verified-batches

python3 -B tools/replay_vllm14.py "$A1" "$B1" "$B2" "$A2"
```

复核器对原始 SSE 哈希、唯一请求 ID、输入 token、结束标记和完整输出独立重算。原始 SSE 提供事件顺序和 token 数量，时间戳来自客户端的单调时钟。复核器核对每个 chunk 的 token 数、客户端记录的单调性和区间边界，计时精度依赖采集端。吞吐区间覆盖该组最早客户端请求到最后一次 SSE 完成。TPOT 用首末 token 事件时间差除首 chunk 后 token 数。`--receipt` 也接受带原始 SSE 和物理派发收据的完整受控窗口。服务身份、设备归属和退出验收由实际测试窗口记录。
