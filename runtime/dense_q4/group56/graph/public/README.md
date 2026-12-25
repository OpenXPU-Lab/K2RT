# K2RT Dense · GROUP56

在已有 Dense v1.1 DSO 中附加一张 1.0 扩展表。单 PD、同进程、同一打开线程、同步设备视图。原版 v1.1 表仍为 120 B。新表 24 B，视图 256 B，按 Linux x86-64 实测。CPU 只做图选择和描述符检查，不接收设备中间张量。GGML 代码沿用 [MIT 原许可](LICENSE.llama)，Common 来源和许可见 [DUO56](../../duo/public/README.md)，K2RT 增量按 Apache-2.0。

## 入口

```c
k2rt_dense_group56_api group = {0};
k2rt_request query = {1, 0, 0, 0, sizeof group};
uint32_t written = 0;
k2rt_status rc = k2rt_dense_group56_get_api(&query, &group, &written);
if (rc == K2RT_OK && written == sizeof group && group.major == 1 &&
    group.minor == 0 && group.bytes == written && !group.reserved && group.run) {
    rc = group.run(ctx, &view);
} else {
    /* Incompatible ABI. Do not execute. */
    return K2RT_VERSION;
}
return rc;
```

ctx 必须由同一个 Dense 1.1 open_device 创建，复用该 ctx 对应的 CommonQ4Workspace。所有 C++ 借用对象应来自同一份 Common DSO、同一 runtime_mutex。权重用 CommonQ4Weight 指针、实际 generation 和已上传 payload 的设备 span，owned 为空。设备 span 用 root base、root bytes、相对 offset，最后两字段 0。必须在调用前校验指针的所有权，ABI 的 C++ 借用不是任意不可信地址的验证服务。caller 在整个消费期间保持权重、X、输出、标量区、workspace 及 lease 存活，彼此不交叠。权重 256 B 对齐，X、Y、ws 64 B 对齐。禁止交错借用其他会覆盖量化缓冲的操作。

| op | 输入 | 输出和 lease |
|---|---|---|
| CAPTURE=1 | 连续 F32 X[M,2048]，M=1…512，N=2048/5632/6144 | 一个 Y[M,N]，第二路全零。空 lease 接收本次实算的激活编码和尺度 |
| GU=2 | M=1，N=5632/6144，同一个 X | 两个 Y，按原图顺序各绑定 w 和 ws，lease 必须为空指针 |
| KV=3 | M=1，N=256，同一个 X | 两个 Y，通常 V 在 K 前。lease 必须是 CAPTURE 留下的同一输入、generation 和 workspace |

图内 X 的 generation 独立于两份权重的 generation。X 的身份包含图内对象、数据地址、根缓冲、类型、四维形状和步幅。写入覆盖 X、工作区 epoch 变化、图结束或最后一个消费者都会使原快照无法继续使用。扩展分组开始后发生异常即作废本次图，禁止在可能已写出的张量上重试。上层负责执行隔离、退出、健康与恢复。

## GGML 调度和风险

保持 K2RT_KL1_GRAPH=1、K2RT_KL1_PCI、GGML_KUNLUN_COMMON_Q4=1 和 GGML_KUNLUN_Q4_ACT_SHARE=1。关闭其他融合试验和 profile，保留原 W8、V7 及逐行 mode2 默认值。

* K2RT_KL1_GROUP 缺省或 0 使用原 project 调度。capture 只接首投影，后续仍走共享 lease。duo 在 capture 基础上允许 M1 的同宽相邻节点一次提交。
* 只有同一个 X 且恰剩两次消费，两个输出区不重叠，两个常驻权重形状和布局都通过，才允许双矩阵操作。跨过的节点只能是 VIEW、RESHAPE、PERMUTE、TRANSPOSE。Q 后遇到 RoPE 按原图执行，不能把 V、K 提到活跃中间值的写入位置。保留原序 SwiGLU、Down、旋转、残差、KV 写入。PP 只复用编码，不使用双矩阵核。
* 不匹配的节点保留原分支。合并条件失败时仍可能只对第一个节点执行合法的 capture。非目标模型如 K4096 的 Llama 继续使用原来的 ordinary 和 prepared 路径。关闭原激活共享、激活 profile、关闭必要 W8/V7 或逐行模式时停用扩展。未知开关值和错误的 ABI 拒绝。原 project 和 Dense 的准入限制保持不变。
* 带根分配的新 buft 由上层合入。需要同步修改 k2_span 和 k2g_pd0 的根查找以及 packed 权重视图，保留 offset、范围、代次和设备核验。当前只接原 project 的普通单域缓冲。不能据此宣称验证了其他根布局。

## 复建和回放

使用 [DUO56](../../duo/public/README.md) 的 KL 和 OUT/include。需要原 K2RT 头、native_arena、layer56 源目录和 out/libk2rt.so，main56 原 project 和原 single-rms queue 增量。frontend tar 顶层为 llama，基于 f68cd9ff。构建入口核对父版 SHA，所有改动位于临时副本。用与原件一致的 GCC 12、CMake、Ninja、XRE、XDNN 和 CC/CXX。输出目录预先建空。相同构建内做逐字复编，跨绝对路径的 GGML 产物需另核 SHA。

```sh
D="$BASE/graph/public"
bash "$D/build.sh" "$K2RT" "$KL" "$LAYER56" "$PROJECT" "$QUEUE" "$OUT/include" "$FRONT_TAR" "$GRAPH_OUT"
bash "$D/sim.sh" "$PATCHED_GGML_KUNLUN" "$GRAPH_OUT/dense" "$K2RT"
bash "$D/mock-api.sh" "$K2RT" "$KL" "$LAYER56" "$GRAPH_OUT/dense"
python3 -IB "$D/check_tools.py"
python3 -IB "$D/replay.py" baseline full56p2.json full56t2.json full56l2.json
```

模拟输入 PATCHED_GGML_KUNLUN 是已应用桥接的 ggml/src/ggml-kunlun 目录，含 ggml-kunlun.cpp、k2rt-dispatch.inc、原始 q4-activation-share.inc。也可在临时目录组合 GRAPH_OUT/ggml 与同源 q4-activation-share.inc。模拟用原始 activation_begin、activation_end、activation_write、图生命周期和实际分组逻辑，替身执行器只确认传参和依赖。不会运行设备指令。

mock-api.sh 将真实 Dense 实现、扩展和 Rust 池与模拟 XRE/Common 一起构建，复跑父版用例并验证四次分组、六次逻辑投影、20 项拒绝及出错后锁定失败状态。此测试只使用宿主内存。

运行时同步绑定同次构建的 libggml-kunlun.so.0、libk2rt_dense_q4.so、libkunlunk200.so.0 和父版 libk2rt.so，使用修复后的 374 项程序。保留原 e2e56.one 全部门，给 status 增加 group=get(r'K2RT_GROUP56 ')。对同一启动、同模型、同输入和上下文的 0/capture/duo 三臂分别保留单份结果。先核查关闭与父版整图逐字一致，再逐组核对所有步的全词表 SHA、top1 和 NLL。使用带真实 M1 和 PP 的输入。compare 要求目标模型两类联合均命中，fallback 要求非目标模型无扩展执行且原计数不变。

```sh
python3 -IB "$D/replay.py" compare off.json capture.json duo.json
python3 -IB "$D/replay.py" fallback llama-off.json llama-capture.json llama-duo.json
```

K2RT_GROUP56 中 grouped = capture_pp + capture_m1 + 2 × (gu + kv)。dense_submissions = ordinary_pp + ordinary_m1 + grouped。单域且无旁路时 workspace_calls = dense_submissions + prepared_pp + prepared_m1。shared prepared_matmuls 还包括 2 × kv。meta 为略过的纯视图数。扩展的 declines 是扩展筛选未命中数，原 K2RT_GRAPH56 的 declines 保持原共享路径回退口径。原 common_paths 只统计旧 launch_mv 分支，不能把它减少当作真实发射减少。上述调用次数均为逻辑投影，物理提交、等待和速度仍需实际外层观察。
