# 从 OpenCL C 仿射索引到 KL1 整数投影

[projection.cl](projection.cl) 直接读取按输出通道存放的权重。权重首地址有 7 字节偏移，每通道保留 2 字节空隙。输入行间有 5 字节空隙，输出行间留 3 个 int。调用者无需先把三块缓冲区转成连续的行主序。

## 离线编译

在含 src 和 evidence 的目录运行。以下命令对接已有 [KL1 镜像](../../tools/kl1/README.md)。使用 Clang 18.1.6 或传入 Zig 0.13.0 可执行文件的完整路径，后者自带该版 Clang。输出必须是新目录。

```sh
python -B compiler/opencl_fleet/frontend.py src/compiler/opencl_fleet/projection.cl evidence/opencl/final build-opencl --shape 3 7 35 --clang "$CLANG"
```

前端读取可信的本地 OpenCL C 1.2 源文件，按 M、K、N 展开构建常数。Clang 对 SPIR64 做类型检查并输出 JSON AST。分析器按声明身份验证两个全局坐标、累加器、归约循环、乘积的两次读取和唯一写回。对每个索引递归提取常数项及行、归约、列系数，并在每个子表达式检查最坏值。允许调换工作项声明顺序和乘数顺序、改名、跨距、偏移及行列转置。每个矩阵必须有一个连续轴，另一个轴不得重叠。只接受加法和乘常数，保守限制各项和中间索引不超过 INT32_MAX。仅支持两个只读 global char 输入、一个 global int 输出，K 为 1 至 64，二维范围为 (N,M)，起点为零。其余控制流、显式转换、多次写入、预处理指令等均不支持。该工具不隔离恶意编译输入。

输出含原始 SPIR64 kernel.ll、manifest.json 与 bridge.c。清单绑定两个准入镜像的实际字节摘要、源文件、IR、桥接代码、矩阵乘实现和各个布局。样例最短输入为 34、320 字节，最短输出为 460 字节。编译时核对 q1.bin、q2.bin 和 tools/kl1/pack.py 的 EXPECTED。此次取自既有 fixed-images 产物。此核对未检验任何在线动态库的实际装载。

## C 接口

与 tensor/matmul_integer.c 一起编译，包含 src/include、src/tensor、src/backends/kl1 三个头文件目录，链接获准的 libk2rt-kl1。单个链接单元只放一个专用化入口。

```c
int32_t k2rt_opencl_affine(int32_t hal, const uint64_t global[2],
    const int8_t *a, uint64_t an, const int8_t *b, uint64_t bn,
    int32_t *y, uint64_t yn, uint32_t *done);
```

缓冲区长度用字节表示，指针须可访问、互不重叠，global 和 done 为独立元数据。y 需按 4 字节对齐。桥接层核对尺寸、范围及重叠，在主机收集 A 与 B，调用原有 k2rt_matmul_integer，成功后才按输出布局散写。每次调用临时分配 M×K + K×N + 4×M×N 字节。done 只计成功完成的图，失败时 y 保持原值。每次成功共 M×ceil(N/32) 图。没有主机矩阵乘回退，未实现 OpenCL ICD、在线编译或通用 SPIR 指令执行。

## 离线复核

第一条用 Python 标准库核对摘要、输入、全部输出及填充字节。第二条另用 Node 重放保存的无外部导入 WASM 模块。第三条在新目录完整重建，需 Zig 0.13.0 和 Node。本轮使用 Python 3.14、Node 24.20.0。

```sh
python -B -S compiler/opencl_fleet/check.py evidence/opencl/final
python -B -S compiler/opencl_fleet/check.py evidence/opencl/final --execute
python -B compiler/opencl_fleet/check.py new-opencl-run --build evidence/opencl/final --clang "$ZIG"
```

对照程序将相同的 OpenCL 源文件用 Clang 编译成 wasm32 LLVM IR，仅把内核调用约定改成 C，由 control.c 提供 get_global_id 并逐工作项调用。另一条路径使用生成的桥接层和原版 tensor/matmul_integer.c，替换 k2rt_kl1_run_one 为从 tools/kl1/lower.py 生成的 q1、q2 主机 LLVM 算术。wasm_libc.c 的有限临时内存仅供这四组测试。两条路径和独立 Python 整数参考逐字比对。主机对照既不装载设备镜像也不提交设备任务。

四组形状共 186 个逻辑输出。按 hal=0 和 1 各检查 13 张图的参数传递。20 个源码变体、4 个非法形状、2 个单字节镜像变异、88 次运行时参数错误均被拒绝。8 次模拟提交失败未污染调用者结果。这些结果覆盖主机编译与算术，实际 Native 和 HAL 设备路径、开销及性能仍需另行验证。
