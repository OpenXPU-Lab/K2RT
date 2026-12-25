# 按专家合批与原顺序归并

四种原始 IQ 格式、按专家共享解包的 CPU ABI、完整模型测试和图内接入见 Qwen4 原量化接入。CPU 一次最多按四行分配逻辑工作区。已适配的三元组由 `dispatch.IQ_FORMATS` 列出。原生 CPU 路径与池内有符号 INT8 投影使用不同的合同，IQ 权重不能交给后者。

从源码根目录运行，依赖 Python 3.10 及以上版本的标准库。单元测试使用自带输入。回放命令需要自行提供原始证据目录。

```sh
python -B -S -m unittest discover -s runtime/moe -v
python -B -S runtime/moe/check.py "$EVIDENCE"
```

第二条的 JSON 应与 `evidence/moe/replay.json` 一致。它核对同一采集启动身份、目录长度、原始校验清单、三组小端 ID 与八个 FP32 分数，校验 down 和 sum 两个抓取结果的 SHA-256。按专家排序、逆序交回，再按每个 token 的原路由顺序逐项做 FP32 乘法与 FP32 加法。2,048 个字必须全部一致。随包仅含输出与各专家原权重摘要，全计算另用原始输入。

## 完整 CPU 复算

另提供原始专家输入目录及匹配的 `ggml-common.h`，结果对照该证据目录的参考回执。

```sh
python -B -S runtime/moe/check.py "$EVIDENCE" --fixture "$EXPERT_FIXTURE" --header "$GGML_HEADER"
```

`reference.py` 只读已核对哈希的 ggml-common.h 网格表。用标量独立实现 Q8_K 激活分块、IQ1_S 和 IQ2_XXS 整数点积、x86 八路累加及横向归约。每位专家单独核对 gate、up、捕获输入的 down 和本次 SwiGLU 串联的 down，投影与末端归并必须逐位相同。SwiGLU 每行最大绝对误差门限 2e-6，相对 L2 门限 1e-5。此样本 4,096 个中间字中 1,104 个不同，最大绝对误差 5.96e-8，未改变后续投影结果。范围限于第 0 层的一个真实 token，未运行完整模型或设备 IQ 内核。

## 接口与限度

- `dispatch.plan(routes, experts, nodes)` 接收同一层的等长 top-k 行。元素是 (expert_id, score)，每行归一化容差 1e-6，原 FP32 分数不再重标。节点快照由调用者授权与核实，物理卡标识和 PD 联合唯一。CPU 使用独立名称与空 PD，只有显式提供该节点时才接受 IQ。设备只接受原生 I8、双向主机中转、128 或 1024 的方阵，分别对应池 FC 的 32 行和 128 行形状。没有 P2P、设备 IQ、重新量化 IQ 或隐式回退。
- 常驻键含专家编号、gate/up/down 原材料顺序拼接的 SHA-256、三段格式与宽度。预算扣除预留、既有和新增常驻量以及每端最大串行工作区。I8 保守计入三套权重和最大值槽、护栏与 64 B 对齐。CPU 仅记逻辑张量量，未估算解释器开销。优先已驻留，再按排队数、占用率和标识排序。贪心放置不驱逐，不保证搜索所有可行组合。预估权重上传只计缺失的权重有效载荷，排除激活、控制量、对齐和护栏。热计划必须由调用方另行提交已确认的驻留快照。
- `dispatch.run` 同步调用按所有者绑定的可信工作函数。`native.NativeWorker` 对三份原生有符号 INT8 行主序权重和正的单矩阵尺度做检查，按行动态量化激活，尾块补零，主机执行 SwiGLU 和反缩放。回调参数见该类说明，须由外层绑定到相应物理卡和 PD 的池 FC 接口并等待成功后返回。当前测试以单位矩阵 CPU 回调核对接口，未连接新设备窗口。没有管理跨进程租约或并行发射。
- 单独的双卡四 PD 合成用例含 160 个 token、320 个路由槽、8 组专家、48 个 FC 描述。初始已有一个专家驻留，预计新增权重为 344,064 B，假设全部成功驻留后重排为 0 B。测试仅执行主机路由和归并，不能据此推断设备带宽、吞吐或多卡加速。

## Strata 流式协议

`runtime.moe.strata.stream_payload(line, context, config)` 接收原 GEN 行和父进程核验后的配置。配置提供 `vocab_size`、`eos_ids`，可选 `reuse_prefix` 与 `max_completion_tokens`。`stream_lines(response, payload, config)` 接受逐行字节迭代器，返回不含换行符的 T 和 DONE 记录。只有末条账本与已发 ID、提示长度、终止原因和缓存计数一致，且流正常结束，才交付终止 ID 和 DONE。中途出错时已输出的普通 token 仍然可见，调用方应终止此次请求，避免重发。

模型路径、单槽与上下文身份、HTTP 状态及内容类型、取消和进程回收仍由原宿主负责。模块不启动服务，不连接模型。离线覆盖运行 `python -BS -m unittest runtime.moe.test_strata`。
