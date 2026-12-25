# KL1 Q8_0 通用 SIMD 投影 v2

两套入口共用 Q8_0 权重面板和行主序 FP32 激活。面板结构为 `[输出组32, 输入片128, 行, 块, 34字节]`。转换保留每个 binary16 比例和 INT8 值。输入位宽、逐元素运算及输出 FP32 布局保持一致。解码以独立的输出为 SIMD lane，预填以独立的 token 为 lane。每条 lane 按 K 升序，分别执行乘法和加法。

参数依次为三个设备指针和四个 u32 值 `N, K, T, output_pitch`。逻辑投影可有多个 N/T tile。预填入口的单次 T tile 最多 32 行，这一上限来自局部累加器布局。N 和 K 分别按 32 和 128 的存储粒度核验，三个视图均有各自的 4 GiB 物理范围限制。切分 N 时，输出仍写入原张量行距，对相邻切片和其它 token 的写入区间保持独立。`compiler/v04/q8_simd_v2.py` 根据调用方给定的单次 `N×K×T` 预算切片。实际缓冲区由 native provider 在提交前检查。

权重上载时核验有限 binary16 比例并保持原始字节。设备在搬入激活时检查可证明的 FP32 指数范围，下界为 -79，上界随 K 和可表示累加上界确定。binary16 比例乘 INT8 是 `2^-24` 的整数倍。在该激活范围内所有非零乘积及顺序累加值保持在有限正规 FP32 范围内。检测到区间外激活时，在当前块开始前保留已完成的 FP32 前缀，接下来按同样的 K 顺序使用标量乘法和加法。该切换只使用原设备数据，不增加宿主传输或重新量化。现有 ABI 按已发射的映像取证，未输出分支命中计数。

```sh
bash /src/tensor/kl1_projection_simd_v2/build.sh ARCHIVE BUILD_A
bash /src/tensor/kl1_projection_simd_v2/build.sh ARCHIVE BUILD_B
PYTHONPATH=/src python3 -B /src/tensor/kl1_projection_simd_v2/review.py BUILD_A BUILD_B REVIEW
bash /src/tensor/kl1_projection_simd_v2/host-check.sh
```

构建使用冻结 XtDK。审查核验双构建、实际 KERNEL 字节、重定位、目标反汇编、局部帧、参数和搬运。宿主回放另验 N/T 切片、超过旧模型尺寸的 K/T、输出步距、有限异常指数回退和保护区。真机须逐入口核验完整顺序 FP32 参考、物理提交和护栏，再比较已驻留的无 profile AB/BA，并执行同一计划的层及完整应用验证。
