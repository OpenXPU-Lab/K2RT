# OpenCL C 1.2 整数矩阵乘前端

这是离线编译入口。输入为 [mm.cl](mm.cl) 所示的有符号字节矩阵乘内核，矩阵按行连续存放，A[M,K] 与 B[K,N] 的零点均为 0。每个工作项计算一个 int32 输出，二维全局范围是 (N,M)，起点为零。K 的范围是 1 到 64。索引、输出字节数或 KL1 图数溢出时拒绝编译。

从项目根目录运行以下命令，输出目录须为新路径。要求 Clang 14 和 Python 3。

```sh
python3 -B frameworks/opencl/lower.py frameworks/opencl/mm.cl /tmp/k2rt-mm --shape 1 4 3
cc -std=c11 -O2 -Iinclude -Itensor -Ibackends/kl1 -Iframeworks/opencl \
   /tmp/k2rt-mm/mm.c tensor/matmul_integer.c frameworks/opencl/fixture.c \
   -L"$libdir" -lk2rt-kl1 -Wl,-rpath,'$ORIGIN' -Wl,-rpath-link,"$libdir" \
   -Wl,-rpath-link,"$xre" -o "$libdir/k2rt-opencl-mm"
```

Clang 使用 CL1.2 规则将输入和内置的参考程序分别编译为未优化 SPIR64 LLVM IR。两份模块须完整一致，包括入口、类型元数据、地址空间、索引、乘加和写回。变量改名或在源码中展开常量可以通过。仅在通过后才输出实际的 `mm.ll`、记录形状与 SHA-256 的 `manifest.json` 以及实现 [k2rt_opencl_mm](k2rt_opencl.h) 的 `mm.c`。运行时通过 [MatMulInteger](../../tensor/README.md) 调用已有的 KL1 Native 或 HAL 后端。没有在 KL1 上执行 SPIR 指令，也没有安装 OpenCL ICD、实现在线编译或支持任意 OpenCL 程序。使用可信的本地 Clang 和源码，编译器本身不提供恶意输入隔离。

[fixture.c](fixture.c) 只供 1×4×3 样例使用。参数为 `native|hal A_BIN B_BIN NEW_Y_BIN`。输入分别为 4 和 12 字节，结果为 3 个小端 int32。每条路线提交 1 张双投影图。设备测试另需按准入流程执行。其他形状直接链接生成的 C 函数，不要复用这个固定形状的测试程序。

## 离线验收

`sh frameworks/opencl/check.sh NEW_OUT RELEASE VENDOR` 使用已有的基线 RELEASE 目录中的 libk2rt.so、libk2rt-kl1.so 和 qimages.h，VENDOR 提供 xtcl/include 与 xre 目录。脚本先生成仅用于主机的 SDK 替身并用 ldd 核对加载路径，再测试两条真实后端路径。独立控制用同一份 OpenCL C 源码在 x86 上逐工作项执行，另以 Python 整数算术比对。控制代码和测试替身不得进入设备程序。

测试含四种形状及跨 32 列分块、错误范围和字节长度、12 种源码改动及 4 种不支持的形状。检查器有意拒绝无法与参考模块逐字节匹配的等价程序。
