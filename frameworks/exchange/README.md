# K2RT 张量交换的 Python 框架入口

`Exchange` 绑定调用方已加载的同一个 Rust Runtime 及同一个普通缓冲 owner。
它协商 `k2rt_buffer` 与 `k2rt_exchange` 1.0，现有 SDK 仍负责创建和关闭 owner。
消费者各持有一个检查过的 opaque token 和一个普通缓冲引用。借用、保留和
查询元数据均没有张量复制或 kernel 提交。创建者可先归还原引用。持有 exchange
token 期间，owner close 返回 BUSY。所有调用和关闭须在 owner 打开线程执行。

```python
from frameworks.exchange.frontends import to_ort_cpu, to_torch_cpu
from frameworks.exchange.sdk import Exchange, Layout

exchange = Exchange(already_loaded_core, current_owner_handle)
layout = Layout.of(5, (2, 3), offset=8)  # FP32，shape=(2, 3)，字节偏移为 8
with exchange.borrow(existing_buffer_id, layout) as view:
    with view.retain() as torch_view, view.retain() as ort_view:
        pytorch = to_torch_cpu(torch_view, copy_to_host=True)
        ort = to_ort_cpu(ort_view, copy_to_host=True)
        assert pytorch.d2h_bytes == ort.d2h_bytes == 24
        # pytorch.tensor 是 torch.Tensor，ort.tensor 是 onnxruntime.OrtValue。
```

两个适配器要求显式 `copy_to_host=True`，通过共享 SDK 的 checked download
将数据复制到独立宿主快照。保留 `CpuImport` 以维持框架宿主快照的生命周期。
`shares_host_snapshot` 由实际 CPU 地址相等判断，只反映框架包装该快照的行为。
没有设备内存导入、CPU 解引用设备地址、隐式 CPU 执行、异步回调或设备指针导出。
CPU 框架导入覆盖小端连续普通缓冲、标量及空张量。当前接受 U8、I8、FP16、FP32、
I32、I64。其他布局和 BF16 可读取已准入的 SDK 元数据，CPU 框架导入返回明确错误。

离线回放复用 SDK 声明的 CPU mock。PyTorch CPU 与 ORT CPU 各持有独立 token，
通过显式传输后执行 Neg 并逐项与独立期望值核对。原件包含 ABI 共享库身份、独立
消费者所有权、传输次数和字节数、零 kernel 提交、回收及拒绝原因。此路径的
CPU 消费是调用方明确请求，现有 PrivateUse1、ORT 自定义算子和 GGML 的设备
部署路径有各自的测试和执行合同。
