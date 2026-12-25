# K2RT FFN57

默认关闭的单 PD0 图级试验，适用于 Common V7 Q4_0、F32 单行、2048 → 5632 或 6144 → 2048。沿用 56d 的 Dense 1.2、Rust 根区、模型权重注册与同一工作区，沿用 374 件修正设备程序。没有新增设备镜像和量化。源码中 Common 扩展为 MIT，GGML 及 K2RT 接线和工具为 Apache-2.0，保留上游 notices。使用 GROUP56 的 public/LICENSE.kunlun 和 graph/public/LICENSE.llama。

## 输入与构建

在隔离构建树依次解开以下三个源码包。前两包建成同一个 group56 目录，本包新增 group56/queue56/public 和 group56/ffn57/public。仅用已校验的上游发行源码、原 K2RT 工具链和修正镜像。发行增量不附 SDK、模型、权重、ELF 或设备配置。

* group56-source.tar.gz，SHA256 355a3e727b7f27d22a3cf6e59648688b608360152c1b8a70aa49d78d8f3fe4d0
* roots56-source.tar.gz，SHA256 ab05d0f86c83b826b68035d5a613a044cacdf47abd26aed537ee25fe4a5e9aff
* ffn57-source.tar.gz，SHA256SUMS.ffn57 仅列新增文件

下列变量与父包构建方法一致。目录均为绝对路径，out 和 component 为独立空目录。base 指向 group56。选定同一组 Common 头和动态库后，将它们分别置入隔离 kl 树的 include/kunlun 和 lib，保持原 soname。严格版复用 QUEUE56，复用死区的版本才需要 provider.sh。下列构建在只读原件配合可写临时树进行。

    d="$base/ffn57/public"
    bash "$base/queue56/public/build.sh" "$libsrc" "$fixed" "$auto54" "$evo55" "$strict"
    # 可选，替代上一行，构建支持 live 的 Common
    bash "$d/provider.sh" "$base" "$libsrc" "$fixed" "$auto54" "$evo55" "$live"
    bash "$d/build.sh" "$base" "$k2rt" "$kl" "$layer56" "$project" "$queue" "$duo_include" "$front_tar" "$out" d "$layer56b" "$layer56c" "$layer56d"
    bash "$d/test.sh" "$base" "$k2rt" "$out" "$original_ggml_kunlun"
    python3 -IB "$d/test_replay.py"
    python3 -IB "$d/verify56.py"

build.sh 在 ROOTS56 临时渲染之后调用 overlay.py。duo_include 含原 DUO56 的 ffn56.hpp。编译同一 Dense 与 GGML 后端两次并比字，核 C ABI 旧入口、FFN57 版本导出和依赖解析。仅在匹配的同一套库上测试，不能混用。测试使用真实前端匹配器、激活代次、Dense 校验、Common 队列函数及模拟设备 FIFO。宿主覆盖 204 种组合，48 次联合命中，24 次冷或忙退回原 GU，另含 43 个零提交负控和五个故障注入。只证明调度与边界。

## 安全条件及实际调用

沿用已验图开关，GROUP 取 duo，M1 必须保留原 GGML 双输入 SwiGLU 和 XDNN 默认流。配置 K2RT_KL1_FFN57。0 为关闭，split 和 tail 仅接纳全不重叠的视图，split-live 和 tail-live 另允许下述死区复用。严格 Common 不提供 live，错配零命中会被审计拒绝。未启用 GROUP、非本合同、额外使用者、其他设备、元数据间隔、等待资源未齐或流不匹配时继续原图。安全性依赖原 GGML 图分配器对跨图输出、地址生命周期及未声明别名的约束。禁止并发改写、跨线程、伪造借用句柄和跨图保存。

只消费相邻的两个同 X 投影、双输入 SwiGLU 以及其唯一 Down。Gate 取 GLU 的 src[0]，Up 取 src[1]，允许原两投影顺序互换。对原图所有源边计数，不越过任何其他实际节点。借用的 X 和三个中间张量的消费者数必须为 2/1/1/1，禁止 view 及禁止融合的节点。显式检查根区全域及 offset、活动 token、Common 身份、上传和代次、原权重指针和尺度区、同一工作区与默认流、已有 57/59/64 及眼阵。首次调用可走原路径完成准备。成功后按原序退休 X 两次和 H 一次，失效输出 KV 摘要。关闭依然使用原 owner 的守卫、根区清理与健康门。

联合分支顺序为 57(X) → 59(G,U) → 原 swish 和 mul → 57(H) → 64(Y)。五次逻辑提交，XDNN 作为一个逻辑调用。split 在 59 和 GLU 后各增加一次显式等待，连尾部共三次。tail 一次。统计只含分支显式等待，SDK 内部同步不在其中。首发前全零报告才可原路回退。非法 owner、token 和代次拒绝，首发后错误终止或将 owner 标记失败，禁止同进程重试。异步失败区间取 (completed, submitted]。

live 增量只允许同一 GGML 缓冲及同一根身份，旧 X 在 GLU 写 H 时已经读完，旧 X、G、U 在 Down 写 Y 时已经读完。位掩码按五个阶段分别为 X=3、G/U=6、H=28、Y=16，权重、尺度、临时空间为 31。禁止 H 与 G/U 同址，禁止 H 与 Y 同址。阶段由同一默认流保序。没有变更 GGML 分配计划。

## 实机门槛

1. 先核先前的 M1 独立组件 A/B/C，保留原 check 与 timing 分开。若选 live，另在 live 的 kl 上构建下面的独立只测精度的组件，操作由正式 owner 完成。环境 K2RT_QUEUE56_PAIR=1。A 为原始参考，B/C 严格分段及尾等，D/E 复用 X→H 与 G→Y，F/G 复用 X→H 与 U→Y，H/I 复用 X→Y。各对先 split 后 tail。逐字检查最终物理分区、被覆盖槽的存留值、保护区和外部 X。被 Y 覆盖的中间值用 A/B/C 独立核验。输出摘要中的各臂均为诊断，无价格。

       bash "$d/bench.sh" "$base" "$k2rt" "$kl" "$rust" "$component"
       "$component/ffn/a/ffncheck57" check PCI F 1 G.q4 U.q4 D.q4 X.f32 OUTPUT_PREFIX

2. 在同一组动态库、同模型和输入下依次跑 0/split/tail，或 0/split-live/tail-live。先对父图全词表与样本逐字，再用 replay.review(record, lines, mode, scratch56, model56, mib=..., model=True) 保存原始 GROUP56、PROOF、FFN57 行。每次均要外部主控独立验证进程、动态库、锁、硬件队列、模型与收尾。review 属于附加计数门。收齐后调用 replay.verify([off, split, tail], reuse=False)，live 版用 reuse=True。若只测回退用 fallback=True，禁止将零命中算作命中。scratch 和 model 参数与真实启用状态一致。默认要求全部 FFN 五个视图受根保护。
3. GROUP56 只统计剩余组。dense_submissions = ordinary_m1 + ordinary_pp + grouped + 3 × FFN_hits。保持原 prepared、workspace、GU+FFN_hits、ordinary_m1+FFN_hits 守恒。对照实际物理发射，不把显式少等当作速度或物理队列减少。首次未命中应检查 pattern、unsafe、candidates、misses。通过后单独配对计时，不用精度窗开销代替。

## 证据范围

check56.json 和 mini56.json 是已完成的父版组件和一套 Mini 整图的脱敏汇总。verify56.py 可独立验证计数，带 incoming 和 base 参数时核原件及 logits。evidence.py incoming --timing --variant tail1 --tag m 读取独立时序原件，先核同合同精度，后按 ABBA/BAAB、BCCB/CBBC、ACCA/CAAC 两向分别返回整数纳秒之和与相对差。仅 B/C 隔离 QUEUE56 的等待差异。FFN57 整图与 live 别名仍需独立上卡验证。
