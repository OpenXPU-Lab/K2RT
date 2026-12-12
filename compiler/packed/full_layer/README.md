# 17,408 × 5,120 门投影的设备对照

在 Linux 源码根目录使用只读 SDK、[首 32 行验收](../admission/README.md)的私有 release、编译器 gate 原件和空输出目录。构建复用 [Bonsai 宿主](../../../examples/bonsai/gate.c) 的固定哈希版本，补丁只应用到输出目录中的副本。实际使用与首 32 行相同的两个指令镜像。

~~~sh
bash compiler/packed/full_layer/build.sh "$SDK" "$ADMISSION_RELEASE" "$GATE" "$OUT"
~~~

独占设备窗口的固定命令参数是 k2rt-gate、块数、镜像名和原始模型绝对路径。块数限 0、1、8、544，每窗先 ptq 后 llvm，最后另做 544 块反序。0 块只核验上传、回读、绑定与释放。镜像使用相同的 PD1、三指针参数、4 簇 × 16 核和同一 Rust 所有者。实际执行依赖现场原始 5,993,834,848 字节 GGUF，校验完整目录和指定权重张量的 SHA-256。只读取目录及 blk.0.ffn_gate.weight 的 19,496,960 字节。确定性合成的 INT8 激活尺度为 1。模拟测试只有第一块是真实权重。

在打开设备前，CPU 逐组独立解码、精确整数点积、按组序分别舍入单精度乘法和加法。每块执行前后均回读四块完整分配，包括八段护栏。输出预填含块号和位置的 NaN，执行后核对全部填充区，按行提取 FP32。每块手写版输出 1024 字节，生成版 2048 字节。完整物理输出分别为 557,056 和 1,114,112 字节。两者紧凑结果均为 69,632 字节。物理格式变化使逐块上传与回读量不同。

## 复验

在包含 src 和 evidence 的内部证据根目录执行。每个臂目录须含 receipt.json、xre.csv、timings.csv、y.bin 和 physical.bin。以下命令在本地核实地址、每次传输和同步、物理输出、全部行的已知摘要、相对顺序和三个计时范围，无需 GGUF、SDK 或设备。窗口的来源、硬件计数、身份和健康状态由独立设备守门程序确认。

~~~sh
python -B compiler/packed/full_layer/review_layer.py 544 ab "$PTQ" "$LLVM"
python -B compiler/packed/full_layer/review_layer.py 544 ba "$LLVM" "$PTQ"
python -B compiler/packed/full_layer/review_layer.py 0 ab "$ZERO_PTQ" "$ZERO_LLVM" --replay evidence
~~~

可选的 --replay 使用内部目录中的首块私有切片和原始 ELF、反汇编，在本次实际地址上回放每个核，核对全部 DMA 与栈范围。每次提交复用同一组设备视图，SDK 轨迹逐次核对三个指针。仅首块单独做指令解释，全层数值由现场 CPU 参考和离线固定摘要核对。禁止随公开包分发私有模型、切片和模拟 SDK。

config_sync 从 SDK 配置开始到流等待结束，dispatch_sync 是每次 Rust run 入口到同步返回，两项分别累加。stream_wall 从第一块开始准备到最后一块完成校验，含每块输入输出传输、回读、首次绑定及校验，排除读取模型、CPU 参考、打开设备、初始代码和激活上传、关闭设备及落盘。报告中的缩短百分比以手写版时长为分母。两种方案同时改变了算术、有效工作核数、搬运量和输出布局，双顺序仅作机会筛选。该范围为一条单位尺度输入的门投影，不包含其他 FFN 算子和整模型推理。
