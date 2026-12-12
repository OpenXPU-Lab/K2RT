# 多层量化图与临时内存复用

这个独立 CPU 实验验证从 IREE Stream 提取活跃区间、改写绑定、重编译和逐样本推理的完整过程。KL1 的固定两段图使用另一个 [绑定入口](../../tools/kl1/README.md)。此目录没有为多层图生成 KL1 镜像，也不会访问卡。

在 Linux x86-64 上安装 Python 3.10 以上、NumPy、IREE compiler 和 runtime，保证 `iree-compile` 和 `iree-dump-module` 在 PATH 中。已核验编译器为 3.12.0rc20260917，提交 `2b05c5dbb2f2ecb27c0d3941e80ee8d2f16e890d`。从 [UCI 原始数据及许可](../../examples/digits/README.md) 取得 E. Alpaydin 和 C. Kaynak 的 Optdigits 压缩包。脚本验证固定 SHA-256，原始数据使用 CC BY 4.0。在源码根目录执行以下命令，使用新输出目录。

```sh
bash compiler/deep/check.sh /absolute/path/optdigits.zip /absolute/path/output
```

## 从图到可执行程序

[generate.py](generate.py) 复用 [digits.mlir](../digits.mlir) 的有符号投影、按通道对称舍入和饱和语义。各图含 3 至 8 个 64×64 INT8 隐藏投影和一个 32×64 INT8 输出头。IREE 把投影、舍入和饱和融合到同一 dispatch，所有隐藏层共用同一个可执行体，输出头另用一个。每张图实际执行 4 至 9 个 dispatch。

[planner.py](planner.py) 以闭区间表示每个中间量从首次产生到末次读取的生命周期。同一 dispatch 内末读和新写必须分开。分配器接受不同长度和二的幂对齐，按起点排序后选第一个放得下的空段，并复查整数溢出、边界和冲突。Stream 适配器只接受本次核验的六份编译器输出，逐项检查调用顺序、读写模式、生产者偏移、输出头 subspan、分配与释放的时间点，再比对完整摘要。编译器变化时先复核 IR，不能只更新摘要。

每个深度真实编译下列三份 VMFB，并以 IREE `local-sync` 分别加载执行。

| 文件前缀 | 临时区 | 改写 |
| --- | ---: | --- |
| `original` | 128 B | 编译器原始 Stream |
| `reused` | 128 B | 交换交替复用的两个 64 B 槽 |
| `separate` | 深度 × 64 B | 每个中间量独占一段 |

改写同时更新两项动态偏移、输出头的静态子区、分配和绑定范围，并移除依赖旧偏移的 `util.assume.int`。128 B 和 192 至 512 B 指 Stream 中该临时区的容量，未计外部张量、编译器或 runtime 的其它分配。IREE 原始方案本身已经复用，此处没有相对原始 IREE 的内存节省。

## 独立数值验收

[evaluate.py](evaluate.py) 用固定随机种子置换并加符号的 Hadamard 投影，首层增益为 8，其余为 2，右移 4 位，恰好半步时远离零舍入。只用训练集 3823 行拟合岭回归输出头，前 10 行输出用于分类，其余 22 行为零。参考实现用 NumPy INT64 全图计算，再逐项核验每个 VMFB 返回的 32 个 INT32 分数。

已核对 18 份程序各 1797 个测试样本，共 1,035,072 个分数。按深度 3 至 8 的分类正确数依次为 1651、1648、1651、1646、1648、1648。每个深度另有 13 项 Stream 篡改拒绝检查和 9 项区间分配负例。每个 `dN/` 输出目录保留原图、三种 IR、VMFB 和 dump、`plan.json`、参数和逐项参考，以及含输出摘要的 `verified.json`。
