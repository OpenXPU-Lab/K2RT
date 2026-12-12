# W8A16 层间驻留实验

仅供开发。现有会话函数一次处理一项，返回时将结果复制到宿主。此处直接使用同一个 Rust 所有者的张量池图接口，保留原来的 32 普通投影和 33 合并前馈算子。新增 34 和 35 只在 Rust 特性 `w8_resident` 与提供者的 `K2RT_WITH_W8_RESIDENT`、`K2RT_WITH_W8A16` 同时启用时可用。默认构建不提供这条链。单进程、创建线程、同一物理域、连续行主序。未接入现有 vLLM 在线适配器。没有 CPU 计算回退。

## 持有和提交

`graph.hpp` 提供 C++17 受限构造器，`pack.hpp` 是已有 W8A16 不可变权重的宿主格式化工具。构造器不拥有缓冲、不调用设备、不拷贝输入。调用方保留现有上下文、所有 256 字节对齐的租约和原始权重身份，直至执行完成。接口示意见下。完整的 CPU 模拟调用见 `check.cpp`。

```cpp
namespace r = k2rt::w8_resident;
r::Shape s{m, width, inner, output, epsilon};
r::Sizes bytes{};
r::Graph graph{};
int status = r::sizes(s, bytes);
if (status) return status;
// bindings holds live leases allocated by the same pool using bytes[slot].
status = r::build(s, bindings, graph);
if (status) return status;
k2rt_batch_metrics_v1 metric{};
return tensor.run(owner, graph.data(), graph.size(), &metric);
```

* M 在 1 到 64，K 在 64 到 65536 且为二次幂。门控宽度 N 和下一投影输出 Q 分别至多 65536 和 262144，均为 64 的倍数。矩阵元素数受现有 INT32 上限约束。eps 由调用者提供，须为有限正正规 FP32。所有槽不同，禁止复用同一输出和输入。初始化后保持权重不变。
* 非零键租约绑定 gate、down、projection 和各自的 max，以及 constants、gamma。对原始 2N×K、K×N、Q×K 的有符号 INT8 数据与原始逐通道 FP32 absmax 分别调用 `pack`。矩阵字节逐字复制，拒绝 -128。按原会话先计算 1/g 再计算 mx×(1/g)，g 为通道最大值，全零时取 1。额外填充只用于物理布局。常量来自 `mlp_constants`，gamma 为原始 K 个 FP16。
* 其余槽使用零键并按 `sizes` 精确申请。输入 x 和 residual_in 可以来自同一 Rust 池的已完成前驱，或通过 tensor.upload 完整初始化。也可以将四个描述符添加到相同类型的上游图中，一次预验证及一条流等待。原始池只验证字节范围与角色，调用者负责输入实际元素类型和权重身份。
* 计算成功后，下一残差使用 residual_out，下一投影结果使用 projected。可继续在同一池中提交后续图。仅当需要宿主边界时显式 download。拒绝后不读取任何输出。已提交失败时按现有所有者状态执行 drain，不能证明完成则不回收、不重试。

| 节点 | 租约的角色 | 计算边界 |
| --- | --- | --- |
| 33 | x，gate 和 down 的矩阵及尺度，constants，mlp_tmp，ffn | 原始 2N 门控投影，FP16 SiLU 舍入、乘 up、down 投影。产生 FP16 [M,K] |
| 34 | 0 为 ffn，1 为 residual_in，6 为 add_tmp，7 为 sum | 两份 FP16 分别转为 FP32，得到未舍入和 S |
| 35 | 0 为 sum，1 为 gamma，5 为 residual_out，6 为 rms_tmp，7 为 normalized | 两个独立 FP16 输出 R 和 Z |
| 32 | normalized，projection 及其尺度，fc_tmp，projected | 真实读取 Z 执行下一投影，产生 FP16 [M,Q] |

34 与 35 的 shape 是 M、K，尾部全零。35 仅使用 params[0] 存放 eps，其余参数必须为正零。34 与 35 的偏移均为 0。35 的两个结果只能在整批成功后供外部读取，同一图内后继可读取二者。35 使用以下顺序，所有乘积与加法在 FP32 计算。

```text
S = float(ffn) + float(residual_in)
R = half(S)
inverse = 1 / sqrt(sum(S * S, row) / K + epsilon)
Z = half((float(R) * inverse) * float(gamma))
```

## 源码依据与边界

发布副本中 cpufast2.py 第 499 至 505 行在上一层 MLP 与下一层 attention 之间调用输入归一化。cpufast.py 第 353、377 行将模型的 variance_epsilon 交给 torch.ops._C.fused_add_rms_norm。所附 q8kv/csrc/cpu/layernorm.cpp 的 fused_add_rms_norm_impl 使用未舍入和计算方差，再读取已舍入的 residual 乘逆均方根与权重。x86 的 cpu_types_x86.hpp 定义 8 路累加和按通道归并。参考文件 SHA256 前缀分别为 d2fb682c、f9299bc1、477ee8bc、ba7e06fb。

该 CPU 源文件与现场加载的 PyTorch 扩展是否逐项同源尚未确证。模拟器按该源码的 8 路顺序计算。设备候选显式调用 XDNN reduce_sum、scale、sqrt、constant、div 和两次 broadcast_mul。链接成功只说明编译所用 SDK 有对应符号。KL1 对各形状的可执行性、归约顺序、近似、FP16 转换、次正规数和现场 SDK 的最终逐位结果都未测。不能据此声称与原混合模型等价。

## 离线复验

从项目根目录使用独立空输出目录。构建要求 Linux x86-64、Rust 1.85、g++、SDK 头文件及链接库。模拟器要求 F16C。compile.sh 只编译和查阅 ELF，不启动真实提供者。mock.sh 只启动没有链接 XRE 或 XDNN 的独立 CPU 进程。

```bash
bash tensor/xdnn/w8_resident/compile.sh "$OUT" "$SDK"
bash tensor/xdnn/w8_resident/mock.sh "$OUT"
python3 -B tensor/xdnn/w8_resident/trace.py "$EVIDENCE/device" "$OUT/frozen-traces.json"
```

模拟用例取 M=1、8，K=2048，N=6144，Q=2560，使用合成稀疏权重、非均匀逐行尺度与显式试验 eps=1e-6。每种形状执行两轮，下一轮交换 residual_in 和 residual_out 的租约。另用全新输出测试 35 的两份结果在同图中成为 34 的输入。模拟 FC 使用标量点积，不模拟 SDK 实际的动态激活量化或硬件性能。测试核对所有边界位型、一次图等待、图内无传输、输入初始化与诊断读回分账。覆盖错误形状、非规范参数、权重角色、错误所有者、未完成上传、别名、错误末节点、跨线程、默认特性拒绝以及提交、归约和等待失败。

## 真实数据接入

trace.py 读取冻结的原始事件摘要，核对 169 份实际权重和两臂相邻 G→F 的输入输出，排除最后一层独立头。该记录只捕获现有 ABI 边界。私有 capture-03 的第 512 行 G 与同步 M=1 的对应摘要一致。M=8 的三个已存 G 样本来自其他动态拼批，与同步组摘要不同，严禁跨批拼接。

如将来获准复测，应在同一轮同一层用原始 W4、W5、W6 及 mx、G 的输入、实际残差入值、下一层 FP16 gamma 和真实 FP32 eps 填充上述租约。按事件 SHA 复核原始权重与激活。必须补取同批 residual 的前后位型和模型参数，当前采集也缺少 W6 字节。先完整比较 ffn、residual_out、normalized 和 projected 的原始位型，再评估硬件代价。仅有形状或摘要不能重建这些输入。

MiniCPM 的同批采集入口和驻留图文件映射见 [MiniCPM 诊断采集](../../../examples/minicpm/README-ADJACENT.md)。该入口使用现场 native 参数，历史摘要只保留身份。
