# SD1.5 的分块 W8A8 卷积

`k2rt-conv` 接收三个小端连续 FP32 文件，`x.f32` 为 [1,C,H,W]，`w.f32` 为 [O,C,3,3]，`bias.f32` 为 [O]。固定零填充 1、步长 1、膨胀 1、分组 1。C、O 是 32 至 320 间的 32 倍数，H、W 在 1 至 64 间。数值要求有限、绝对值不超过 10¹²，非零合成尺度须可表示为正规 FP32。默认形状为 C=O=320、H=W=64，其它形状在命令末尾追加 C O H W。允许的形状范围不代表全都做过实机验证。

从源树根目录执行以下离线构建。第三个参数为已从同一源码版本构建的池化 FC Rust 动态库。构建会运行模拟后端和故障注入测试。可选 PyTorch 测试也仅使用模拟后端。

```sh
bash frameworks/conv/build.sh "$OUT" "$VENDOR" "$POOLED/bin/libk2rt.so"
LD_LIBRARY_PATH="$OUT/bin" python3 -B frameworks/conv/test_torch.py "$OUT/mock-conv"
```

使用 PyTorch 时，将此目录加入模块搜索路径。输入和返回值均为 CPU FP32，模块复制评估态参数。每次调用创建一个进程和一个独立池，权重在一次调用内跨块常驻。没有梯度、自动图替换或 CPU 计算兜底。设备运行仅在已准入的独占窗口进行。

```python
from torch_conv import Conv2d

op = Conv2d.from_float(layer.eval(), "/path/to/k2rt-conv", pd=0)
y = op(x.detach())
```

## 数值与执行边界

宿主按整张激活的绝对最大值 Sx 和每个输出滤波器的绝对最大值 Sw[o] 分别量化。用 FP32 先乘 127 再除最大值，最近偶数舍入后裁剪到 ±127，零张量产生零编码。每块按行优先收集至多 128 个输出位置，K 轴依次为输入通道、核行、核列，边界和不足 128 行的尾块补零。XDNN 的四个 Xmax 与四个 Wmax 各填 127，得到无缩放的 FP32 点积。宿主逐输出通道乘以 FP32 的 `Sx*Sw[o]/16129` 再加偏置，关闭乘加收缩。通用输入若整数点积超过 FP32 精确整数范围，结果服从设备 FP32 精度。固定捕获另行检查所有点积的绝对值小于 2²⁴。

每块通过 K2RT 的 Rust 池与同步 FC 接口借用六份带双侧 256 B 护栏的租约。W、Xmax、Wmax 通过三个不可变键重开。每次核验全部输入和所有护栏，Ymax 只校验护栏。任一读取、提交、等待或关闭失败均不发布成功回执。全量回读包含诊断开销，计时字段只覆盖 FC 接口与流等待。

## 固定捕获与复核

W5 的 `fixtures.py` 散列为 `9046623fafeb55ecfa3b85fdee0c8ce881dfb52fd3449f1577bc248fc7dc128a`。它从 SD1.5 的 CPU 参考运行中取出 `stage-input-0.bin` 首分支，经 32 组 GroupNorm 和 SiLU 得到输入，权重和偏置来自 `input_blocks.1.0.in_layers.2`。上游运行从种子 20261109 的高斯隐变量开始，时间步为 999，首分支使用空提示。该样本是固定噪声推理产生的真实中间激活。这里验证单层，未运行整条生成流程。

先用 NumPy 在 CPU 上生成预期散列和误差报告。校验器锁定八个原件，重算量化码和逐通道最大值，通过九个独立的空间位移和 FP64 矩阵乘法计算整数参考，检查四角循环补边、卷积核反转和共享尺度的负控。分别报告相对于 PyTorch 量化和浮点卷积的偏差。设备程序只读取三个 FP32 输入文件，不读取任何参考输出。

```sh
python3 -B verify.py --hashes "$FIXTURE"
python3 -B verify.py "$FIXTURE"
```

各阶段在独立空目录中执行，经负责人核验设备健康、SDK、文件身份和前一阶段结果后依次推进。下例中的 STAGE 依次为 `audit`、`single`、`full`，分别发起 0、1、32 次 FC。输出 `dots.f32` 为 [位置数,O]，`y.f32` 为 [O,位置数]，位置数依次为 0、128、4096。完整结果可直接重排为 [1,O,H,W]。

```sh
"$OUT/bin/k2rt-conv" "$STAGE" 0 "$FIXTURE"
python3 -B "$SRC/frameworks/conv/verify.py" "$FIXTURE" --check "$PWD" "$STAGE" 0
```
