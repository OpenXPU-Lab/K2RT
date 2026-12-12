# K2RT v0.2 框架分层验收

以实际 MiniCPM5-2B 配置确定模型入口，`architectures=["LlamaForCausalLM"]`。固定版上游注册表将它解析到 `models/llama.py`。模型共 42 层，隐藏宽度 2048、16 个 Q 头、2 个 KV 头、头宽 128。历史私有 provider 是独立源码线，标准 vLLM 平台组件按以下合同另验。

| vLLM 0.30.0 合同 | 固定上游路径与 K2RT 接入条件 |
| --- | --- |
| 平台 | `vllm.platform_plugins` entry point 返回全限定平台类。只允许一个外部插件生效。显式 CPU 目标先提早返回，检测异常只记日志。启动契约需要核对最终实际类及运行后端，配置与 dtype 不支持时显式失败。自定义量化可在 `pre_register_and_update` 注册，`check_and_update_config` 校验。基类默认 dispatch key 是 CPU。 |
| Worker | `parallel_config.worker_cls` 接受全限定字符串。Worker wrapper 加载通用插件并调用设备初始化和关注 rank 的 `initialize_from_config`。K2RT worker 必须报告本进程实际 owner、可用内存、rank/PD、加载/热身、健康和销毁结果。 |
| ModelRunner | 上游 CPU/GPU worker 自行选择 runner，K2RT 的 worker 应拥有自己的 runner。首个固定支持范围需完成连续批输入排布、真实权重加载、`execute_model` 与 `sample_tokens` 契约、layer 路由和输出/采样。MiniCPM5 由 Llama 实现派发，应按真实 BF16、量化投影权重与 head 路径绑定。 |
| Attention | `Platform.get_attn_backend_cls` 联到上游 selector。自定义 backend 注册和 capability validation 必须覆盖真实 head、dtype、block size。至少提交 metadata builder、每请求 query/seq 长度、block table、slot mapping、causal 与 output 的真实位置合同，而后在 prefill、decode、跨页独立验收。 |
| KV cache | 配合 worker 所声明的 `KVCacheSpec`、`KVCacheConfig` 和 runner 的 cache 初始化，四套几何、容量、属主和世代需一致。按 backend 的 `forward_includes_kv_cache_update` 选择唯一写入位置。分配、释放、写入事务和 prefix cache 的正反例都需要返回显式状态。 |

`audit_upstream.py DIST_TGZ K2RT_SRC` 读取本地冻结 PyPI sdist，校验完整 SHA-256、33/33 固定源码锚及 K2RT 对应源散列。它不导入 vLLM，标准 K2RT server 完整门实跑为 0/5。

`run_cpu.sh` 在无网、无加速设备挂载、空 `/sys` 的已有 Linux CPU 容器中执行。将源码、已安装的 CPU torch 环境、固定 ONNX/ORT wheels、NumPy wheel 目录分别只读绑定到 `/src`、`/torch`、`/ortw`、`/npw`，新证据可写绑定到 `/out`。该命令优先验证同一真实模型边界的实际 CPU 框架算子和错误传播。输入来源是已冻结的第 0 层 O projection、残差和 gamma，三者和原输出、配置都校验 SHA-256。两条框架入口没有装载任何 K2RT provider。

`matrix.py` 合并本轮审阅、实际 CPU 原件和明确标为历史的已有 IREE/GGML 验收，分母按真实边界、完整层、节点和源码锚分别给出。
