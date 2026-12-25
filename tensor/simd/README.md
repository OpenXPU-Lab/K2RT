# KL1 FP32 SIMD 加法

该设备源处理两个各 256 个 binary32 的连续输入，得一个等长输出。三个区间均须 64 B 对齐并相互独立。每个有效 worker 读两个独占的 64 B 区间，两次八元素向量加后写一个完整区间。零、次正规数、溢出、无穷和 NaN 通过设备内整数位算法处理。NaN 约定仅要求输出 quiet NaN，不约束 payload 一致。位算法与 SIMD 思路来自 OpenXPU-Lab 已冻结的 llama.cpp 后端，保留原有版权与 [MIT 许可证](LICENSE)。

在 Linux 中提供固定 XtDK 与 emulation 解包目录（父目录包含 xtdk/ 和 emulation/），并先创建输出目录。运行：

```sh
bash tensor/simd/build.sh "$TOOLCHAIN" "$OUTPUT"
python tensor/simd/check_image.py "$OUTPUT"
g++ -std=c++17 -O2 -fsanitize=undefined -DK2RT_HOST_TRANSPORT -x c++ tensor/simd/add.xpu tensor/simd/check.cpp -o /tmp/k2rt-check-simd
/tmp/k2rt-check-simd
```

XtDK 生成的设备镜像为 1,676 B，汇编含两条 vvadd_s、两条 GM2LM 和一条 LM2GM。宿主传输替身验证 65,536 个数值以及缓冲保护区。首次直接生成的 ELF 的节对齐为 1，提取器拒绝；指定函数对齐并经目标 LLVM IR 复建后通过校验。此模块保留在候选库，尚无真机分配、注册或数值记录，不能从静态指令宣称真实 SIMD 吞吐。
