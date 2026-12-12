# 固定 32 行 PTQ 门投影准入

使用同一份 Bonsai 层 0 门投影前 32 行和确定性合成 INT8 输入。两种镜像在 PD1 使用相同的 4 簇 × 16 核配置、三指针、6 参数字和 PC 0。手写 ptq 每簇 4 核各算两行，llvm 每簇 8 核各算一行。两者分别比较全部 1024 和 2048 字节，并提取相同顺序的 128 字节 FP32 结果。只覆盖首个切片，不能从中推断整个门投影、完整模型或物理利用率。

## 离线构建和复查

在 Linux 源码根目录使用私有空输出目录。构建以打包好的手写版 v2 为输入。仅使用模拟 SDK 运行程序。生成版的模拟继续使用实际的 transport.xpu 和 arithmetic.ll。私有样本、模拟 SDK 和设备依赖均不分发。

~~~sh
bash compiler/packed/admission/build.sh "$SDK" "$PACKED_V2_RELEASE" "$GATE" "$OUT"
python3 -B compiler/packed/admission/review_gate.py "$OUT/release" "$PACKED" "$GATE"
python3 -B compiler/packed/admission/review_gate.py "$OUT/release" "$PACKED" "$GATE"   "audit,ptq,$OUT/mock/ptq-audit" "audit,llvm,$OUT/mock/llvm-audit"
~~~

PACKED 指手写 PTQ 的反汇编和原件目录。GATE 指编译器生成的 gate 目录。复查固定计划、ELF、原始与补零镜像、所有 64 个核的全局和局部访存、同步、数值参考和两套布局。指针偏移跨越低字的符号位时，生成版两处分支各可跳过五条指令。比较跨地址的执行步数时按这两条分支归一化，逐核原始步数保留。该解释器采用顺序执行和 IEEE binary32 假设。

## 设备窗口

仅限指定负责人独占执行。每窗重新核验身份、双锁、健康、服务与计数，任何异常均停止后续窗口。独立工作目录运行 k2rt-codegen，位置参数依次是模式和镜像。每一臂保存 receipt.json、xre.csv 和 y.bin。由 verify_gate.verify(directory,mode,kind) 重建完整事件与结果，review_gate.py 使用实际回执地址逐指令重放。脚本本身不能证明设备来源。

1. audit 依次验证 ptq、llvm，各绑定一次且零提交。使用本窗回执复查地址和全部 DMA。
2. run 依次验证 ptq、llvm，各提交一次并复查。前两窗完成后才可运行热轮。
3. warm 顺序为 ptq、llvm。
4. warm 顺序为 llvm、ptq。

每个 warm 进程仅申请和绑定一次。首轮单列，后五轮报告从 SDK config 开始至对应 stream wait 结束的单调钟时长和中位数。区间含参数设置、提交、同步及包装器开销，排除预上传、输出重置和回读。每轮先填不同哨兵，提交前后全量回读四块分配及其八段护栏。y.bin 依次保留全部轮次的物理结果。比较仅表示这份输入在两个执行方案下的同步成本，两方案同时改变了算术代码、工作分配、搬运量和输出布局。模拟计时不用于设备性能结论。
