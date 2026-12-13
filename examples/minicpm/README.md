# K2RT W8A16 与 MiniCPM5-2B 混合推理

同批 MLP、RMS 及 QKV 的额外观测见 [诊断采集说明](README-ADJACENT.md)。

vLLM 0.25.1 完整请求对照及原始 SSE 复核入口见 [在线测试](../../docs/research/vllm14.md)。

使用共享 K2RT Rust 租约和 XDNN provider。FC 和 SwiGLU MLP 使用 FP16 激活、常驻 INT8 行权重和 FP32 逐通道修正，MLP 在同一流上执行，最后等待一次。单进程单线程持有者。vLLM 并发由同一 worker 串行提交合批计算。CPU 负责分词、调度、embedding、norm、RoPE、attention、KV、采样，预填非融合时还处理激活。只支持明确的混合模式。本次协议未提供全设备模式或完整 GGML 后端。

从 K2RT 根目录运行 `bash examples/minicpm/build.sh "$OUT" "$SDK"`。SDK 包含 xre 与 xtcl，构建脚本只编译和检查依赖。`bash examples/minicpm/mock.sh "$OUT"` 在独立 CPU 测试库验证数值、重用和失败路径，需要 F16C 和 NumPy。仅将 libk2rt-vllm.so 和相邻 libk2rt.so 用作设备组件。按所有者窗口核对现场 XRE、XDNN 实际 SHA、设备身份和 `ldd -r`，通过后运行 `K2RT_W8_TRACE=1 python3 -B examples/minicpm/check.py "$OUT/libk2rt-vllm.so" --pd 1`。128 MiB 池、两次零输入热身、M=1/1/8/1、K=2048、inner=6144，输入 FP16 1 和 0.5、稀疏逐通道映射权重。10 次公共算子和 100 次 XDNN API 调用，设备任务数单独核实。

对照使用[历史 vllm-k200 插件](https://github.com/OpenXPU-Lab/.github/blob/main/research/historical-evidence.md)的 adcd8e4b 版本，采用 原始 scripts/run_2b.sh 默认 512、PD1、W8A16 和 OpenBMB/MiniCPM5-2B 单分片 14fb8e7f…。仅在候选更改 `K200_W8A16_LIB="$OUT/libk2rt-vllm.so"`，同一经校验的 qcache、模板、启动参数与环境。在两个独立进程运行 `python3 -B examples/minicpm/client.py --out NEW_DIR --port 18481 --pair p1 --run LABEL`，每次使用新目录和唯一 LABEL。只有 API 未提供 token ID 时可两臂同加 --text-only，并标明仅文本相等。TTFT 来自客户端接收的首 token 或首非空文本，不等同于设备预填。保留对应原始 SSE、usage、服务路由、错误和健康。诊断进程可单独启用 K2RT_W8_TRACE=1。要求 K2RT_W8 初始化、实际 worker 动态库映射、模型数值和每层调用证据，严查旧插件捕获错误后切到 CPU 的情况。不可复用历史脚本锁、PID 或空闲状态。

`K2RT_W8_ARENA_MIB` 配置 K2RT vLLM ABI 的独占设备预算，默认 3584 MiB，支持 128 至 3584 的整数。预算覆盖常驻权重、逐通道因子和 scratch。用目标模型的实际加载、预填与并发请求验证容量。`K2RT_W8_HOST_CORR=1` 在支持 AVX 与 F16C 的宿主对普通 FC 的回传结果执行逐通道修正。`K2RT_W8_REUSE_SCRATCH=1` 在同一 owner 内保留至多八组精确尺寸的 scratch 租约，总有效区间上限为 24 MiB。

`K2RT_W8_LAZY_FACTORS=1` 需同时启用 host correction。仅用于普通 FC 的权重从设备读取全局 scale。融合 MLP 第一次使用某权重时，按 8、16、32 或 64 行准备同一组 FP32 逐通道因子。每个 inner 尺寸保留一组当前 ±1 常数。扩容会重新上传相关表，固定小批次和增长批次可分别测量常驻区及传输。

`worker_lifecycle.py` 可作为 vLLM CPU 0.25.1 的额外 `vllm.general_plugins` 入口加入私有运行目录。将它作为 `k2rt_vllm_worker.py` 放入该目录，并在独立 Python distribution 的 `entry_points.txt` 中登记 `k2rt_w8_worker_retire = k2rt_vllm_worker:register`。通过 `PYTHONPATH` 提供目录，并把 `k2rt_w8_worker_retire` 加入现有 `VLLM_PLUGINS` 列表。该回调使用 worker 已打开的 K2RT ABI 句柄，确认释放成功后将原句柄清空。用相同的正值 `--shutdown-timeout` 配置两个在线对照臂，核对实际 worker PID 的 `worker_retired`、运行时归还及服务健康记录。
