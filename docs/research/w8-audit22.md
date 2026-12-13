# W22 W8A16 执行位置审计

[审计接口](../../compiler/platform/execution_audit22.py)接收已选定路径的算子清单、实际执行位置和可回查的观测。每个执行实例使用唯一 ID，包括层号、阶段、步号或分片号。选路阶段生成 intent，执行器只在对应操作完成并拿到证据后提交 event。两个阶段之间应保持相同的执行所有者，审计通过后才提交结果。多域使用各自预期的 owner。

| 执行位置 | W8A16 实例 |
| --- | --- |
| `HOST` | 进程和会话管理、容量及资源描述检查、提交和等待管理 |
| `K200` | XDNN 的 FC（算子 32）或融合门控（算子 33） |
| `CPU_EXPLICIT` | 已在所选混合臂声明的 CPU attention、普通 FC 的 AVX/F16C 数值修正或其他宿主张量算子 |
| `CPU_FALLBACK` | 原定设备算子被报告走 CPU 回退 |
| `UNKNOWN` | 无法确认位置，或原生返回码、所有者及计数不足以确认完成 |

普通 FC 的宿主数值修正在设备结果下载之后执行。融合门控走独立的设备合同。Rust resident 的 W8A16 描述校验只证明形状、参数和资源角色符合准入，执行位置还需要运行后证据。兼容 ABI 初始化有两次 FC 热身，分析单次应用调用时，应从热身结束后在同一会话取计数。 [XDNN 会话](../../tensor/xdnn/w8a16/session.cpp) · [资源角色](../../runtime/resident/w8a16.rs) · [MiniCPM 适配器](../../examples/minicpm/vllm.cpp)

前后采样检查物理域、租约所有者、generation 和 stream 不变。单次成功调用增加一次 wait、一次 download 和对应的一次 linear 或 gated。采样由持有同一已核验原生会话的线程执行，前后之间只包含待验调用。聚合日志用于交叉核对。并发臂需要每个 owner 各自采样。mock 与原生 ABI 有相同字段，部署侧须先核对 provider 身份。证据 ID 应定位到原始返回码和前后快照。

```python
from time import monotonic_ns
from compiler.platform.execution_audit22 import (
    Audit22, ExecutionEvent, OperatorIntent, Placement,
)

owner = "worker-a:pd1:session-1"
audit = Audit22([
    OperatorIntent("decode.17.l0.q", (Placement.K200,), owner),
    OperatorIntent("decode.17.l0.attention", (Placement.CPU_EXPLICIT,)),
])
# 示例观测值。实际执行器在各自算子返回时采集。
audit.observe(ExecutionEvent("decode.17.l0.q", Placement.K200, "calls.jsonl:42",
                             owner=owner, observed_ns=monotonic_ns()))
audit.observe(ExecutionEvent("decode.17.l0.attention", Placement.CPU_EXPLICIT,
                             "calls.jsonl:43", observed_ns=monotonic_ns()))
for event in audit.finish().events:
    print(event.operator_id, event.placement.value, event.owner, event.observed_ns)
```

`observe_adapter_log` 解析已知的插件回退与 provider 错误标记。带 worker PID 的日志会把 PID 加进失败事件。日志前置校验应绑定实际进程和完整采集区间。未找到标记只能排除已知的已记录错误。独立的 MLP 融合回退标记用于拒绝所选执行路径，其后继算子的执行位置仍需要逐项观测。

在真实 W15 的 2304 MiB 启动回执中，插件在权重上传返回 -8 后记录了 CPU fallback，之后 FC 返回 -5，SSE 为 0。该事件表明插件报告了回退，张量算子是否实际在 CPU 完成仍未知。真实 W8 组件证据的首个门控调用中，PD1 的 `linear=3` 保持不变，`gated` 从 0 到 1。调用后 ABI 统计为 `waits=4`、`download_calls=4`，独占窗口完成前后还可核对 [0,114] 的整段物理域任务数。前者作为回退负控，后者验证计数字段和物理路径的相互印证。 [W15 脱敏账本](vllm15-arena2304-startup.json) · [原生统计定义](../../include/k2rt_w8a16.h)

```sh
python -B -m unittest compiler.platform.test_execution_audit22
python -B tools/replay_vllm15.py --recorded docs/research/vllm15-arena2304-startup.json --arena-mib 2304
```
