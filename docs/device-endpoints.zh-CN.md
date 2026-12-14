# 设备端点与实测选路

[English](device-endpoints.md) · [Q4 与既有混合图接口](q4-resident.md)

## 实现边界

Host 编译器能够规划并执行带设备端点的同步计算图。相邻实现可以在同一域、同一会话内交接已经完成的张量。当前尚未验证新组合在 K200 上的速度、异步重叠或动态迁移。

| 入口 | 当前能力 |
|---|---|
| [Graph](../compiler/platform/mixed35.py) | 从有报价的区域和搬运节点中选路，提交前检查整条路线 |
| [Native IO](../compiler/platform/native_io36.py) | 调用既有上传和下载 ABI，绑定 Linux 下实际加载的 Native、owner、XRE 库及传输计数 |
| [显式迁移](../compiler/platform/resident36.py) | 支持 H2D、D2H、同域与跨域 D2D。传输服务由调用方提供并独立准入，禁止隐式宿主中转 |
| 原生计算区域 | 要求同一 owner、会话和物理域，实际视图匹配，区域内无隐式搬运。旧 M28/M1 的状态及保护区读回仍走原路径 |
| Q4_0 和 W8A16 | 保留 FP32 和 FP16 宿主边界。与设备端点之间的搬运和类型转换需要分别登记 |
| W4-Gg、IQ3、IQ2 | 仅提供描述及容量规划，无正式执行入口或设备价格 |

## 接入流程

1. 在单线程 [EndpointLease](../runtime/endpoints36.py) 中登记物理分配。资源持有方核实句柄、分配代次、会话、权限和容量。同一块内存只登记一次。已有内容需独立确认后才可导入。
2. 将租约、驻留状态摘要、每域 HBM 和 L3 的池索引及预留容量交给 Graph。Q4 的 `resident_graph` 在 KV 等既有状态之外，另加全部已登记的设备分配。代码及端点外的临时区也要计入预算。登记完成后再建图，分配清单改变时重新编译。
3. 用 `EndpointStorage` 和 `EndpointSlot` 绑定具名视图。同一槽位可直接交接，写入时生成新的内容代号。相同 dtype 不意味着可共享地址。
4. 用 `graph.endpoint_scope(..., slots=(inputs, outputs))` 绑定精确报价。池、偏移、范围、容量、底层分配共享关系、布局和形状参与定价。真实句柄及代次在执行时核验。使用 `register_endpoint_region` 登记纯设备区域，或用 `register_endpoint_transfer` 登记单张量搬运。搬运不改变布局，类型转换和重排需要独立准入。
5. 在 `Program.execute` 的准入回调中校验外部原件及其来源。摘要只用于定位证据。计算实现收到具名读写端点，返回证明并通过同步完成检查。传输必须报告方向、字节数和证据。D2D 出现宿主流量即拒绝。调用方须如实提供计数。
6. 执行结果不确定时暂停该租约。独立确认任务排空后方可恢复。失败写入保持无效，未经证实保全的输入重新建立。借用的内存由原持有方释放，释放失败须独立确认。计价图禁止在后台下载设备张量用于调试。

## M、计价与派生格式

[MLP.describe](../compiler/lowbit/mlp35.py) 对 M=1、4、8、16、32 分别建键。当前 H3584、I18944 路径只有 M1 能进入准备和执行。[成本记录](../compiler/lowbit/cost36.py) 同时绑定硬件、实现、矩阵形状、权重身份和布局、分组、激活编码范围、精度合同、引擎、放置、资源预算和图范围。`select(..., lookup_price=...)` 使用匹配的整次实测。冷启动另计一次准备开销，已驻留路径禁止重复收费。旧接口仍接受原有范围内的报价。

分项包含权重和尺度读取、激活编码、DS 重排、SDNN MAC、EW 恢复、RS 部分和、部分和写回与读取、CL Sum、发射、等待、跨域搬运、输出汇集、预处理与上传。融合区间可以同时标记多个分项。规划器按完整墙钟时间计算，重叠区间不重复相加。未测项保留未知，不能从 W8 带宽外推 W4 价格。

[DerivedPanel](../compiler/lowbit/w4gg.py) 使用独立于 GGUF 的派生身份，绑定原始密集或 GGUF 张量、量化算法摘要、组大小、尺度类型、布局、运算合同及有序分片。G128 B 样例按 N32 存放有符号四位码，激活使用两份全行 A8。两个整数点积分别乘系数，逐步按 FP32 舍入后相加再乘组尺度。最终归约合同从正零按组递增左折叠。M1 K256 N512 的码和尺度分别为 65,536 与 2,048 字节，Q、参数和部分和分别为 4,608、64 与 4,096 字节。保护区、代码、原输入和最终输出另计。此处只核算容量，尚无 G128 设备执行、最终归约或速度结论。

## Host 复验

```sh
python3 -B -m unittest runtime.test_endpoints36 compiler.platform.test_resident36 compiler.platform.test_native_io36
python3 -B -m unittest discover -s compiler/lowbit -t .
```

[选路测试](../compiler/platform/test_native_io36.py) 在宿主夹具上调用 Native 的上传下载包装，验证计入两次搬运后整图最优选择可以变化。[迁移测试](../compiler/platform/test_resident36.py) 覆盖四种搬运。合成时间只用于验证算法。
