# KV57 可见域尺度资格包

适用于已固定 Common 0.7.22 的实验增量。默认关闭，沿用原设备算序与严格 QUEUE56。软件按各文件 SPDX 许可，保留父包 public/LICENSE.kunlun、K2RT Apache-2.0 与原第三方 notices。源码包只含文本，不含 SDK、设备镜像、模型或可执行文件。上游修正集 374 个程序保持独立，不更改发行清单。新增一个独立 CL，原有 kunlun-kv-max-reduce 不改。

## 隔离重建

按 FFN57 说明展开 GROUP56、ROOTS56 和 FFN57 源。只使用严格 QUEUE56。base 为 group56，lib 是固定 Common 源树，fixed 为已核验 374 集合。原 XTDK 编译器、GCC12、Jammy、XRE、XDNN 及 Ninja 环境，以下目录参数均为绝对路径。build 和 comp 是两个空目录。通过父版原 SHA 的 K2RT Dense55、Native Arena 和 admission 源构建资格器，不能用后续修改过的 Dense 替代。kl 临时目录中的 Common 头及库使用本次双编原件，lib/kunlunk200/kernels 此时仍为原固定集合。

    d="$base/kv57/public"
    bash "$d/build.sh" "$base" "$lib" "$fixed" "$auto54" "$evo55" "$build"
    bash "$d/test.sh" "$lib"
    bash "$d/component.sh" "$k2rt" "$kl" "$rust" "$comp" "$build/cl-a"
    python3 -IB "$d/audit.py" "$build" "$comp"
    python3 -IB "$d/gate.py" "$comp/plan.jsonl"
    python3 -IB "$d/test_gate.py"

audit.py 为固定工具链与构建参数的比字门。它核双编 ELF、无重定位、KERNEL 内容与装载字节、镜像与符号、汇编内 4 个读和 2 个写点及地址配置和围栏、栈、入口和计划。可选给 test_gate.py 追加私有原件目录以复核三种模型旧 7 对回滚结果。通过模拟记录不产生任何实测收据。

## 算序和所有权

仅同步 PD0、单批、无 TP、M1 至 128、单广播掩码、max_bias=0，继承原维度与地址检查，mask 地址和行距须 4 B 对齐。原图使用有穷 F16 K/V 与有限偏置或负无穷的加性掩码。K/V 视图按原半精度打包结果独立寻址，可为行优先或头优先。Flash 头广播不改变共同尺度。每个物理键槽只要有一个查询给它有限偏置就可见。按 F16 0xfc00 或 F32 0xff800000 精确识别负无穷。负零、极小有限数和极负有限偏置均可见，不设置阈值。

64 个工人分别遍历 first=4*tid+256*j 的 4 行组。S 为 32 的正整数倍，组末无尾。每次从 q*ms+first*bytes 获取 8 或 16 字节，最多 M 行。仅在有可见位时加载该物理行与对应全部头，每次 2*D 字节，D 为 64 或 128。最大字节终点分别不超原 tensor4_span，乘积和偏移受 INT_MAX 限制。半精度绝对值去符号后按无符号位序比较，含次正规。无贡献写正零。每个工人只写两个 uint32，偏移 4*tid 与 256+4*tid。每个工人必须发出，不能留下上轮 partial。原 4×8 reduce 中只有第 0、1 簇的 core0 工作，分别线性读 256 B。start=0，count=64，row=old=-1，不读取 seed、脏行或历史峰值。原始参数分别 72 与 84 字节。额外 1024 B 临时区前半为 partial，偏移 512、768 各写一个原码。原 peaks 的 0、256 偏移各写 32 B。峰值在首个 FP32，其余七字为零。原 Flash 按前四字取最大值，原 full 参照以有效最大值比字，槽排列无需一致。

同一个 FlashState 持有代码和临时区，沿用原 mutex 和准备流。每次覆盖全部有效位置。替换原 kv_max_prepare、两次 findmax 及 kv_max_finish，不修改或播种外部 KV 峰值缓存。保留原量化、QK、PV、softmax 和必要同步。除初次装载及分配等待，不增加逐层等待或读取掩码。两次显式提交并不表示总物理队列差值一定为零。只计两个新路径调用时仍须核真实物理队列。

全遮测试仅检验尺度为零，未定义全遮 softmax。已遮蔽的非有限 K/V 不会进入本 CL 的幅度扫描，但原 QK/PV 仍可能读物理内容，整图要求 K/V 有限。未支持 NaN 或正无穷的 mask 及可见非有限 K/V，设备热路径不做额外值域读回。原启用 large PP 时 M>128 会递归拆块，每块 mask 基址偏移，完整物理范围峰值相同。直接逐子块计算可见并集会改变数值合同，本包明确拒绝这种用法。不要在同一进程切换候选、开启 TP 或将诊断状态带入生产。

## 设备资格与复验顺序

先在独立 owner 窗口做资格，现场控制器独立承担身份、独占、入场、物理队列、健康与退场门。按原 K2RT admission、libk2rt.so 与匹配 Common 实路径设置 DENSE54_LIBRARY_REALPATH、DENSE54_XRE_REALPATH、DENSE54_XDNN_REALPATH、DENSE55_K2RT_REALPATH。禁用 LD_PRELOAD、HPC54 旁路和 profile。资格器在编译期间只嵌入两份核验过的镜像及符号，先检查代码上传回读。执行前检查 plan，实际仅执行独立授权的 index，不允许失败重试。

    kvcheck57 --plan INDEX
    kvcheck57 check BDF INDEX

每个 index 独立进程，PD0 2 发 1 个计算尾等，另有代码装载、同步传输、关闭等。全输入、输出、128 个部分最大值、2 个原码、双峰值和所有未写区域及保护区回读逐字核验。index 0/1 为 M1、S512 可见 17；2/3 为 M64、S512 非前缀并集；4/5 为 M17、S256 有 mask 行距与远端单槽；6/7 全遮；8/9 为 S1024、32 个 KV 头；10/11 为 S16384、M128；12/13 次正规。偶数 F16，奇数 F32。gate.component 检查计划、回执与各 PD 发数。

资格通过后，独立临时核目录逐件验证原 374，再仅增加 cl-a 中新增的 .bin 与 .entry，使用 KUNLUN_KERNEL_DIR 指明该临时目录。保留原 Common、Rust、模型与提示身份门。固定 M1_FAST、PP_FAST 关闭，K2RT_KL1_KV57 仅 0/1 变化。对照旧结果应重现原分歧，新结果要求同图七对逐字、实际命中及无额外旁路；不能要求错的回放结果在修复后保留。gate.gate(record, lines, layers) 为附加的 basic 门，按原始四个上下文及实际查询批次复算。分裂的 GGML 子图数不等于 Flash 次数。其他负载不得挪用此门。无卡验证不证明硬件行为、性能或整模型质量。
