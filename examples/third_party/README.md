# TensorFlow Lite Micro 正弦回归

这个样例使用 TensorFlow 作者已经训练、导出的 [Hello World INT8 模型](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/examples/hello_world/models/hello_world_int8.tflite)。原件 [hello_world_int8.tflite](hello_world_int8.tflite) 共 2704 字节，SHA-256 为 `505ee4fae7fa46ab67bea4c08b4969eb3eb8b9114c50595ec4a29d9a27993202`。上游提交为 `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1`，随附上游 [Apache 2.0 许可证](LICENSE)。[sine_data.h](sine_data.h) 是根据此文件生成的静态导入结果，转置了权重、折叠零点偏置并预计算定点乘数。未重新训练或更换模型参数。

## 计算如何分配

[reference.py](reference.py) 只接收上面的固定摘要，检查三个 FULLY_CONNECTED 节点、输入输出、数据类型、量化参数及激活，生成导入头文件。三个点积的形状依次为 1→16、16→16、16→1。每个输入按量化后的有符号字节传入。权重的零点为零。输入零点以常量 `bias - zero_point × sum(weights)` 折入偏置，避免将非对称输入扩展为超范围的 INT8。

[sine.c](sine.c) 将三层矩阵乘依次交给 [MatMulInteger](../../tensor/matmul_integer.c)。每层通过原生或 IREE 入口提交两段 KL1 运算，前段做精确恒等投影，后段给出 INT32 点积。每个样本共六次设备发射。层间数值回到 CPU，加校正后的偏置、执行 Q31 乘法和两次舍入、加输出零点并夹紧。前两层的 ReLU 零点均为 −128，与有符号下界相同。CPU 没有在线替代矩阵乘法。这条路径属于静态导入的异构推理，不能推广到任意 TFLite 模型、全设备驻留或加速收益。

### 通用后处理

[requantize.h](../../tensor/requantize.h) 对连续的 [位置,通道] 张量进行有检查的可选偏置加法，适用于全连接输出和按 NHWC 展平的卷积输出。调用者可给单个或逐输出通道的非负 Q31 乘数、0 至 31 位右移、输出零点及激活上下界。先对高位乘积取最近值，正负恰好一半时向正方向取整。第二次右移取最近值，恰好一半时远离零。元素数量、偏置加法和缩放参数在写入前检查。本模型每层共用一个乘数，另有 [独立测试](test_requantize.c) 覆盖不同通道的缩放、极值、溢出和非法输入。

## 独立数值基准

Linux x86-64、Python 3.10，依赖 `numpy==1.26.4`、`tflite-runtime==2.14.0`、`flatbuffers==24.3.25` 和 `tflite==2.18.0`。在项目根目录操作。已构建的正常或审计版库见 [KL1 构建说明](../../tools/kl1/README.md)。

```sh
python3 examples/third_party/reference.py "$CHECK"
cmp "$CHECK/sine_data.h" examples/third_party/sine_data.h
K2RT_TEST_SINE="$CHECK" bash tools/kl1/tests/host.sh "$OUT" "$XRE/include"
```

CPU 上使用 TFLite 的 BUILTIN_REF 解释器逐个推理 −128 到 127 的 256 个输入，独立保存每个输入的第 1 层 16 字节、第 2 层 16 字节及输出 1 字节。产品的两个入口使用同一正式 Rust 库、已编译的 IREE VMFB 和测试专用 XRE 替身，替身运行 KL1 算术生成器的宿主编译结果。原生、IREE 均逐字节匹配解释器的 8192 个中间字节和 256 个最终字节。三份 8448 字节文件 SHA-256 均为 `3cda035f68362f3cd6a84c020f871835a3e499381bb04824620c7b406c45b867`。这是宿主验收，不能从它推出实卡结果。

## 实机切片

在已批准的独占设备窗口中，由负责人用 `LD_LIBRARY_PATH="$OUT:$XRE/so" bash examples/third_party/build.sh "$OUT" libk2rt-kl1-trace.so` 链接跟踪版。调用格式为 `"$OUT/sine" native -128 y.bin`。第二种入口名为 `hal`，每次只传一个有符号输入值，每次运行使用单独的输出目录，跟踪器会写出 xre.csv。三组值 −128、0、127 对应 reference.bin 中偏移 0、4224、8415 的连续 33 字节。两条入口各三次共需 36 个任务。解释器及参考文件只供独立复核，执行程序不读取答案。

2026-12-11 的 `sine-02` 设备记录中，两条入口的这三个输入均与独立解释器相符，逐层对比共 198 字节。PD1 任务增量为 36，PD0 增量为零。该记录使用样例程序 `cf61dc79…`、跟踪库 `bf7db682…` 和 Rust 库 `666da993…`。完整输入域的验证范围仍限于宿主模拟。后续含跨线程重复所有权检查的 Rust 库为另一构建。
