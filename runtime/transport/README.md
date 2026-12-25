# 双 PD 张量迁移和集合通信

每端独立进程在原线程打开 KL1 缓冲区上下文。先在 XRE 可见列表中精确匹配请求的物理 PD，再用对应逻辑槽选择设备并校验 PCI 0x100、型号 0，以及 DEVID 和 ONBOARDID 均等于物理 PD。单独暴露 PD1 时，列表为 [1]，逻辑槽为 0，池和回执仍用物理 PD1。每端只分配一块 4 MiB 池，持有 16 个 256 KiB 临时租约。传输协议只接受操作码、槽号和完整宿主数据块。每次上传均由 Rust 持有暂存并凭票据等待。未写槽无法下载。正常结束归还全部租约、核验空闲容量并关闭池。传输异常时走原有排空和消费契约，缺少完成证明时不主动释放在途分配。

## 接口

从项目根目录在匹配的 Linux SDK 和 Rust 1.85+ 环境运行 `bash runtime/transport/build.sh /tmp/k2rt-transfer "$VENDOR"`。第三参数可指定已独立验证的同版池动态库。构建脚本使用 SDK 替身做离线验证，替身不得进入真机目录。下例用于已经由窗口负责人核验双域身份、共享锁和空闲状态的独占环境，传入全新记录目录及已审二进制的路径。

```python
from runtime.transport.transfer import Session

with Session(records, worker) as group:
    group.put(0, payload)
    group.migrate(0, 1, len(payload))
    assert group.get(1, len(payload)) == payload
```

每个 PD 保留一个逻辑张量。单个调用方串行使用会话，异常应退出会话。每端最多 65,536 次分块读写。迁移保留源，覆盖目标。长度必须与当前张量完全一致，范围为 1 B 至 4 MiB，尾块补零，回读裁至逻辑长度。集合操作先用 `put` 写入两个等长张量，再调用下列方法。

| 方法 | 各端输入 | 两端结果 |
| --- | --- | --- |
| `all_gather(n)` | 256 KiB 整数倍，最大 2 MiB | PD0 后接 PD1，共 2n 字节 |
| `all_reduce_u32(n)` | 4 B 整数倍，最大 4 MiB | 宿主逐元素小端无符号 32 位模加，共 n 字节 |

## 路径与验收

本版明确使用宿主中转。实机快照匹配的 XRE 头和动态库提供 `xpu_memcpy_peer`。本地参考驱动补丁的直连尝试受模块参数和长度约束，失败可退回中转。仅有导出符号和调试桩关闭无法确认当前内核采用补丁或实际走直连。缓冲区 v1 不提供跨进程设备地址导入授权。程序不交换设备地址，不调用 peer 或 ioctl，不更改驱动设置。

设备包只需 `transport/{entry.sh,transfer.py,k2rt-transfer,libk2rt.so}`。由窗口调用 `transport/entry.sh copy`，验收双向各 4 MiB 迁移、每端 2 MiB 拼接及 4 MiB 求和。每轮核验完整目的内容。计时含分块、管道、SDK 和等待，不含初始写入与最终校验。额外核对每条 SDK 记录的方向、地址范围、大小、等待及释放顺序。全流程 PD0 上传 24 MiB，PD1 上传 26 MiB，均下载 22 MiB。计算任务计数预期均为零。

模式 `ab`、`ba` 另需同级 `fc/k2rt-fc`。每组按指定顺序运行串行 A 和并发 B。每轮 PD0 做六次 1024×4096×4096 量化 FC，PD1 独立上传和下载各 4 MiB。单调时钟从放行已就绪的 FC 开始，到传输完成且 FC 回读、保护区检查、写文件、退出均结束。串行组先等 FC 退出。父进程的完整校验与初始化不计时。每组预期发射计数为 [12, 0]。只比较同工作量的区间耗时，不能据此认定 DMA 与内核物理重叠、同 PD 并发或跨 PD 迁移时的计算收益。

本次回执用 `python3 -B runtime/transport/transfer.py --verify-mapped DIR copy` 离线复验。该入口要求完整的可见列表、逻辑槽和设备属性记录。历史回执继续使用 `--verify`。两个入口的末参数也可用 `ab` 或 `ba`。窗口外层按原规则另核对二进制与 SDK 身份、队列、健康和锁。
