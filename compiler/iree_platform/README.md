# IREE HAL 调用驻留的 torchtune 前馈层

这个专用 HAL 在 IREE 3.12 同步 VM 中接收 [torch.export 的原始图和槽位计划](../platform/README.md)。编译和执行同一份 torchtune v0.6.1 FeedForward，使用 Qwen2.5-0.5B 第 0 层的三个完整投影以及 32 条独立单 token 输入。检查点为 BF16，权重转 FP32，算子存储和调用签名为 FP32。CPU 在开启 owner 前准备输入和 PyTorch 独立参考。本项只覆盖前馈子图。

## 执行边界

1. [compile.py](compile.py) 校验结构化输入摘要，读取 SSA 边、形状、权重布局和已复用槽位。按数据依赖生成 HAL MLIR 以及 92 B 的定长可执行描述表，含 ABI 标识、8 个形状和 5 个函数的操作码及绑定索引。构建调用 iree-compile --compile-from=hal，生成 2,485 B 的 ffn.vmfb，另保存源 MLIR、反汇编和摘要。设备算子由 KL1 的 XDNN 提供，编译器未生成通用 KL1 机器指令。
2. [run.py](run.py) 在目标环境重新导出原模块并复核结构化计划及 StableHLO 摘要。只有匹配的 [32,896] → [32,4864] → [32,896] 图进入验证。使用原 tensor ABI 在 PD0 开一个 64 MiB 的 arena。上传三份权重和一份输入，保留 8 个不透明令牌及完整所有权。参数和输入在所有提交间不变。
3. [hal.c](hal.c) 从原 [固定 KL1 HAL](../../backends/kl1/hal.c) 适配，静态链接 IREE VM 和 HAL runtime。ffn_open 借用当前进程和线程持有的 owner。专用 allocator 包装 8 个已分配的驻留张量；每个 HAL buffer 只保存一个令牌。验证形状、连续性、独占引用、域、输入初始化及非重叠身份。加载器要求固定 format、唯一镜像和精确描述表字节。VM 调用 ffn.record，向命令缓冲录制 5 条 dispatch 和 4 个 dispatch 屏障。释放 VM 输入列表后，命令仍持有全部 HAL 引用。
4. ffn_submit 通过 iree_vm_invoke 运行 ffn.submit。真实 hal.device.queue.execute 检查命令状态、令牌存活和设备身份，按录制的函数序号和绑定构造 5 条 tensor 节点，交给同一 owner 的 graph。Rust 层在同一个有序流完成算子和一次显式等待。没有 Python 计算回调，图内没有显式主机中转。失败后禁止该命令再次执行。ffn_close 销毁 VM、HAL 视图和命令缓冲，实际租约仍归调用者直至其 release 和 close。该 C 接口仅供本包同步调用，调用者必须保持令牌存活，调用期间不得改变所有权或跨线程释放。
5. 相同 owner 和输入上的原生 graph 与 HAL 轮流执行。前两轮按原生、HAL 各一次作预热，随后按原生、HAL、HAL、原生记录两组反序对。每轮最终读回 114,688 B，6 份输出逐字相同且每个值满足 |误差| ≤ 1e-4 + 1e-4 × |参考|。检查计数总计 52,412,416 B H2D、688,128 B D2H、30 次完成的 XDNN 调用和 6 次显式等待。3 次 HAL 队列提交共用一次录制。每轮时间是宿主 Python 调用起点到同步返回，含控制开销。VM 创建与录制单独计时。首个 HAL 调用时设备已执行一次原生图，不能将两次首调用当作独立冷启动。未计量 SDK 内部精度、DMA、实际 kernel 数或硬件利用率。

## 离线复建

在本测试平台的源码根目录执行。容器要求预装与 [导出入口](../platform/README.md) 相同的 Jammy 镜像及 PyTorch。runtime 阶段取固定 IREE 与 flatcc 本地源码归档，继承 [原有 runtime 构建](../iree_fleet/runtime.sh) 的校验。构建时绑定只读 SDK 模拟文件，使用相同的 libk2rt.so 和 libk2rt_tensor.so。正式包切换为运行时已通过检查的 SDK worker。已执行过 runtime 时直接使用第二步，输出名称须未存在。

`runtime` 阶段通过 `K2RT_IREE_FROZEN` 读取本地源码归档目录。模拟构建另需 `K2RT_IREE_PLAN`、`K2RT_OFFLINE_TORCH`、`K2RT_OFFLINE_MODEL`、`K2RT_OFFLINE_UPSTREAM` 和 `K2RT_PLATFORM_MOCK`。

~~~sh
python -B compiler/iree_platform/offline.py runtime
python -B compiler/iree_platform/offline.py newmock
python -B compiler/iree_platform/replay.py ../evidence/iree_platform/newmock mock ../evidence/iree_platform/newmock
python -B compiler/iree_platform/package.py ../evidence/compiler/release ../evidence/iree_platform/newmock "$K2RT_IREE_FROZEN" ../evidence/iree_platform/newrelease
~~~

离线专用控制包括重复、无效、错形状的令牌，改变 VMFB 内的可执行表，跨线程调用，录制后释放令牌，第二个算子提交失败和等待故障。后两者要求 SDK 报 83 和 85，owner 退役，无结果回读，关闭返回 -7。所有模拟计时只用于流程复核。

## 现场准入

[window.sh](window.sh) 只供当次窗口负责人使用。使用和原编译图相同的固定 venv、模型与 SDK 环境，核对 SHA256SUMS、k2rt-tensor-worker 执行权限、worker 和 libk2rt_iree_ffn.so 的实际依赖。进入新输出目录，执行 bash "$BASE/window.sh"。安装目录内含 IREE 与 flatcc 许可文件、torchtune 模块及许可，不含模型和模拟 worker。现场完成后，可在本地主机复算。

~~~sh
python -B compiler/iree_platform/replay.py "$RESULT" sdk "$BASE"
~~~

集成安装中的 Rust 核心摘要以 `20ff8ec6` 开头，张量库为 `a74ece8f`，设备工作进程为 `954430f1`。装载器和证据检查器将三者作为一组核对。现场 `compile-iree-01` 运行这套组合，6 份输出共 172,032 个值，原生和 HAL 逐位相同，对外部 PyTorch 参考最大绝差 0.0002491474。两个入口共 30 次 XDNN 调用、6 次显式等待，设备侧任务增量为 PD0 78、PD1 0。热 ABBA 为 943、902、966、917 µs，两个顺序的速度差方向不一致。此处支持导出的五节点静态前馈层，执行原语由 XDNN 提供。
