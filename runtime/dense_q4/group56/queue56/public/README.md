# QUEUE56 · 单 PD、单默认队列的 M1 完整分支对照

本增量依赖 GROUP56 公开源码包。仅适用于独立组件验收。它不改变 GROUP56 或主线图的默认行为。没有新设备程序。Common 增量为 MIT，沿用 [原许可](../../public/LICENSE.kunlun)，控制及测试为 Apache-2.0。

## 为什么需要完整分支

原库 src/q4-common.inc 中 common_q4_submit_shared 同时只容纳一个 pending。common_q4_finish_submit 将该状态改为 post_pending，未放开下一次提交。common_q4_prepare_submit 尚有 preparing 状态。重置这些标志会丢失对工作区和错误的追踪。src/k200.cpp 中 native_reserve 扩容前有等待，load_kernel 有复制和等待。wave102 首次使用还要从 ensure_w8_vendor 生成眼阵。故本实验使用受限的完整分支，同一线程持有原 Common 递归互斥锁直至确认尾部完成。不改变上述 pending 规则。

首发前检查整个分支。程序、工作区和 XDNN context 必须已在同步 A 臂用相同形状和实际数据预热。检查 57、59 和需要的 64 槽，拒绝非默认 XDNN 流、缺眼阵、激活租约未释放、其他待提交状态、代次不符、区间重叠和容量不足。当前只准 PD0 的可信进程内设备 span，标量地址和权重由 CommonQ4Weight 提供，X/Y/H 由调用者持有。传入已核验的空闲、排他、默认流和存活的 owner，所有根分配和借用对象必须覆盖到函数返回。不能并行销毁句柄、修改环境或复用根区间。没有动态分配或装载的显式路径，XDNN 内部行为需实测。

* FFN 为 X → 57 → Gate/Up 的 59 → 原 swiglu_submit → 57 → Down 的 64。原 F32 连续行、XDNN swish 后原位 mul、原通道尺度、原投影归约全部保留。G、U、H、Y 要求分离，不能直接套用 GGML 已经原位别名复用的缓冲。Down 的 57 在同一队列中顺序重用 X 的编码区，两个 59 读取完毕后方可覆盖。必须容纳 F 而非仅 K=2048。
* QKV 为 X → 57 → 59(Q) → 59(K,V)。只对同一输入且连续的三个投影成立。若原图在其间安排 RoPE、写 cache 或其他计算，保留原项目调度，不能预写可能仍活跃的输出。
* 默认 pair=0，每个 59 仅计算一个矩阵。pair=1 时将同宽两路用 n_mats=2 合并，其他步骤不变。必须先验 DUO56 才能在实机实验中选择 1。单次调用只使用一种选择。
* 逐段 B 和单尾 C 复用同一提交函数。B 在每次 59 和 SwiGLU 之后等待，最后一次不重复等待。C 仅在最后等待。两者的发射参数和先后关系相同。没有跨队列重叠假设。

| 分支 | pair | 量化 57 | 通用 59 | SwiGLU / 64 | B / C 显式等待 |
|---|---:|---:|---:|---:|---:|
| FFN | 0 | 2 | 2 | 1 / 1 | 4 / 1 |
| FFN | 1 | 2 | 1 | 1 / 1 | 3 / 1 |
| QKV | 0 | 1 | 3 | 0 / 0 | 3 / 1 |
| QKV | 1 | 1 | 2 | 0 / 0 | 2 / 1 |

报告字段依次为 generation、submitted、completed、waits、quant、generic、wave、glu。SwiGLU 为一个逻辑调用，内部有两次 XDNN 操作。报告不等于物理队列计数。A 臂报告为全零占位，它使用原同步程序。性能只比较 B 和 C 的两个方向。开始前的准备、写毒、全量回读和关闭各自另列。不得将同步减少直接折算为时间收益。

## 失败语义与负控

只有提交前的检查不匹配可以返回 false。诊断程序会直接拒收该轮。首发之后禁止改走其他路径。设备调用错误沿用原库检查和进程隔离。发射错误附当前阶段，尾等待错误附本代已提交和已确认完成的逻辑计数，嫌疑范围为 (completed, submitted]。SDK 参数填充或 XDNN 内部直接终止时以原库的 diagnostic_tensor 阶段及守卫原件为准，不能将整段异步错误归到最后一个算子。逐段等待用于独立重新诊断，不能在出错进程里重试。

test.sh 将同一段 queue56.inc 编入宿主延迟读取模拟器，在 wait 时才读取实参所指的标记值。覆盖 12 条分支、43 个无提交拒绝项，另用五个独立进程模拟 wave102 发射故障、尾等待故障、第二次诊断等待故障、异流延迟及在途激活覆盖。后两种故障会分别破坏 Y 或 Gate。标记值不模拟硬件算术。

## 断网构建和验收

沿用 GROUP56 的源码树和工具链，把 queue56/public 放到 BASE 下。只写新的临时前缀。不要复用父版的发布身份。

```sh
D="$BASE/queue56/public"
CXX=g++ bash "$D/test.sh"
python3 -IB "$D/check.py"
bash "$D/build.sh" "$LIB_SRC" "$FIXED" "$AUTO54" "$EVO55" "$LIB_OUT"
cp "$LIB_OUT/a/libkunlunk200.so" "$KL/lib/libkunlunk200.so.0.7.22"
cp "$LIB_OUT/a/k200.h" "$KL/include/kunlun/k200.h"
bash "$D/bench.sh" "$BASE" "$K2RT" "$KL" "$DENSE11_LIB" "$OUT"
```

实机须主线另行签发，使用与 [DUO56](../../duo/public/README.md) 相同的 DSO 身份环境、PCI、原始权重、行输入及健康门。首轮只做 check，OFF 的 A 先对同一原件的父版 words，再以 A 对 B 和 C 中间及最终输出逐字比对。两项程序分别使用独立输出前缀。测试机保留实物，只交换摘要。

```sh
K2RT_QUEUE56_PAIR=0 ffnqueue56 check "$PCI" 6144 1 G.q4 U.q4 D.q4 X.f32 "$OUT1"
K2RT_QUEUE56_PAIR=0 qkvqueue56 check "$PCI" 256 1 Q.q4 K.q4 V.q4 X.f32 "$OUT2"
python3 -IB "$D/replay.py" CHECK_RECEIPT.json PARENT_CHECK_RECEIPT.json
python3 -IB "$D/replay.py" TIMING.json
```

TinyLlama 的 F 取 5632。check 做 ABC，timing 先 ABC 后 ABBA、BAAB、BCCB、CBBC、ACCA、CAAC。replay.py 只对 BCCB、CBBC 的调用计时分方向汇总。原始结果 JSON 校核调度和计数。若给第二份父件，两个文件都要是含 contract、output、words 的外层回执。上层另核实际动库、程序 SHA、输入模型身份、守卫、租约、日志及健康退出。
