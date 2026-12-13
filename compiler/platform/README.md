# 用 torch.export 编译驻留推理图

[lower.py](lower.py) 接受一个已验证的 PyTorch ExportedProgram 和一个实际矩阵输入。按图签名绑定参数和用户输入，按 ATen OpOverload 对象身份、FX 节点引用和实际 tensor 元数据验证计算。函数名、模块名和打印出来的图不参与匹配。当前支持 CPU 连续、零偏移、静态正尺寸 FP32 的单矩阵输入、单矩阵输出，允许已提升的参数。支持带可选偏置的 linear、SiLU、ReLU、等形状 add 和 mul，以及参数向量或单行参数矩阵的行广播加法。权重布局为 [N,K]，输出为 [M,N]。偏置单独形成一条命令。特殊系数、动态形状、其它广播、任意步幅、未支持的算子、额外输出和超过 64 条命令的图拒绝执行。仅用于受信任的推理模块。

导出的有类型 SSA 有两个消费者。

- [resident.py](resident.py) 使用 K2RT 1.0 tensor ABI。参数及输入保留专属槽位。每个结果从生成至最后一次读取使用闭区间，只在旧值已经读完且行列尺寸完全相同时复用。本轮图复用首个线性结果的存储给另一个线性结果，4 份隐藏结果共用 3 个槽。图结果总计从 2,605,056 B 降至 1,982,464 B，此数不含参数和输入。逐节点 arm 调用 run，整图 arm 仅调用一次 graph。每端由既有 Rust owner 管理 HBM、任务与同步，所有中间结果保持驻留。
- [oracle.py](oracle.py) 用 StableHLO 的 dot_general、logistic、multiply、broadcast_in_dim 等语义编译到 IREE Stream，保存 Stream 并从该阶段继续编译，经 LLVM CPU、VMFB、local-sync 执行。使用 MLIR Python 绑定验证源与 Stream 并遍历操作。主样例包含三个 Stream dispatch。此路径是独立 CPU 数值对照，K2RT 原生图没有借用 IREE HAL。没有 KL1 VMFB 或 IREE 设备性能结论。

## 从模型到结果

主样例复用 [既有输入构造及权重校验](../../examples/torch_mlp/run.py)。上游 [torchtune v0.6.1 FeedForward](https://github.com/pytorch/torchtune/blob/v0.6.1/torchtune/modules/feed_forward.py) 与 BSD 许可逐文件校验，不改模块。Qwen2.5-0.5B 的 BF16 检查点转 FP32，取第 0 层三个完整投影。CPU 对 32 个独立单 token 序列计算归一化的注意力后输入，另以原版模块作参考。驻留图只执行 [32,896] → [32,4864] → [32,896] 的前馈层。FP32 是存储与调用签名，SDK 内部精度未测。

[run_graph.py](run_graph.py) 固定核验导出计划及 MLIR 摘要后再打开设备。两端 16+16 行，权重各一份，四次运行共享 owner、输入和权重。按逐节点、整图、整图、逐节点顺序，每次执行后只读最终结果。要求同一路径四份输出字节相同，每个值满足绝对误差 ≤ 1e-4 + 1e-4 × |参考|。主样例预期显式 H2D 104,710,144 B，D2H 458,752 B。每端共 20 个完成的算子调用、12 次显式等待。wall_ns 仅包括调用和等待，含 Python 调用开销。数据上传、最终回读和开关 owner 均在这个区间外。

## 同形状的端到端选路

[run_routes.py](run_routes.py) 为同一导出计划分别计算 PD0 与 ROWS 的容量和显式传输预算，每项租约按 256 B 对齐。固定输入下，单端需要 54,394,880 B，双端各需 53,346,304 B。每个参与端只上传一次 52,297,728 B 权重，每个请求另传总计 114,688 B 输入和 114,688 B 输出。每端默认预留 64 MiB，SDK 自用空间另计。容量估计由真实 alloc、info 和 stats 复核。

采集模式使用 PD0、ROWS、ROWS、PD0 的两个反序对，每臂一个全新上下文。每次请求将同一组 32 行循环移位，四份输入逐一上传、整图提交、同步、回读，逐值比对 CPU 参考。在同一放置方式下，两次独立打开的结果要求逐字相符。跨放置方式以数值容限为准。每臂按下表分别计时，使用宿主 monotonic_ns。

| 目标 | 计时区间 |
| --- | --- |
| cold | 打开 owner 前至首次读回后，含参数上传、分配、绑定和初始统计 |
| warm | 后三次从当次输入上传到读回的耗时中位数 |
| batch | 打开 owner 前至第四次读回、释放、关闭后，含臂内统计和 Python 开销 |

区间均不含模型加载、图导出、提前生成输入与 CPU 参考、结果文件写入和外部窗口。只表示该子图请求的宿主耗时。两个反序对只能用于机会筛选。[routes.py](routes.py) 对每项目标独立裁决。只有双端在两个顺序都较快才因计时选择双端。没有有效计时或方向不一时优先可容纳整图的 PD0，若仅双端可容纳则按容量选择，均放不下则拒绝。模拟收据不能用于硬件计时决策。显式传入错误或过期的 profile 会报错。使用前先完成外部健康、身份和原始数组复核，保留已审核的 profile SHA-256。回放逐项核对主机、boot ID、PCI、驱动、SDK 链接解析与文件摘要、worker、运行库、编译代码、图、检查点、输入及参考、形状和预算。这里的 ldd 是依赖解析检查，实际运行时装载与设备健康由外层现场控制器独立核验。

[portfolio_routes.py](portfolio_routes.py) 提供显式选用的通用 portfolio 入口。它先验证已审核的收据摘要，再执行原校准的完整 key、数值、传输、owner 释放及 AB/BA 审核。两顺序有严格一致的胜者时，把两种放置作为同一整图的两个候选，以两个顺序耗时的上中位数选路，并核对排序结果与原裁决一致。出现平局或方向不一致时，只有原默认回退可以入选。模拟收据保留原选择并跳过实测候选排序。`selection.json` 中的额外 `portfolio` 字段记录实际候选、采样值、实现摘要和方案摘要。原校准 key 及两份原入口的文件身份继续适用。

## 构建和复核

从 K2RT 源码根目录运行下列命令。离线 Docker 入口使用本测试平台已准备好的 PyTorch 2.11.0+cpu、固定 Jammy 镜像、IREE 3.12.0rc20260917、只读模型和 r2 mock；只向新输出目录写入。第一组另测 [7,17] → [7,11] → [7,17] 两个带偏置的线性层、ReLU、残差和行广播，3+4 分片。该奇数尺寸仅在 CPU IREE 和模拟 owner 上验证。controls.json 记录 11 项导出拒绝及 4 项故障，routes 的 tests.json 记录 12 项容量、身份和收据拒绝检查。

容器入口通过 `K2RT_OFFLINE_TORCH`、`K2RT_OFFLINE_MODEL`、`K2RT_OFFLINE_UPSTREAM` 和 `K2RT_PLATFORM_MOCK` 读取使用者提供的本地依赖。`--replicas` 使用 `K2RT_PLATFORM_REPLICA_MOCK`。

~~~sh
python -B compiler/platform/offline.py graphcheck
python -B compiler/platform/offline.py routecheck --routes
python -B compiler/platform/verify.py ../evidence/compiler/graphcheck mock
python -B compiler/platform/verify_routes.py ../evidence/compiler/routecheck
~~~

SDK 包只安装源码、校验过的上游模块、许可和指定的三个运行时文件，外部提供 Python、SDK 和检查点。输入目录须为完整 resident/bin，不要指向 mock。

~~~sh
python -B compiler/platform/package.py "$BIN" "$UPSTREAM" "$NEW_GRAPH_INSTALL"
python -B compiler/platform/package.py "$BIN" "$UPSTREAM" "$NEW_ROUTE_INSTALL" --routes
~~~

仅限窗口负责人按 [现场脚本](window.sh) 或 [选路脚本](routes_window.sh) 中的固定环境执行。给 k2rt-tensor-worker 执行权限并核对整个 SHA256SUMS 后，在每个独立空目录内调用对应安装目录的 bash window.sh。以下是等价的主要命令。最后一条用于另一次已获准的执行，缺省不传 profile 时只按容量选择。

~~~sh
python3 -Bs "$BASE/compiler/platform/run_graph.py" "$BASE" "$MODEL" "$BASE/upstream" "$OUT"
python3 -Bs "$BASE/compiler/platform/verify.py" "$OUT" sdk
python3 -Bs "$ROUTES/compiler/platform/run_routes.py" "$ROUTES" "$MODEL" "$ROUTES/upstream" "$CAL" --collect
python3 -Bs "$ROUTES/compiler/platform/verify_routes.py" "$CAL"
python3 -Bs "$ROUTES/compiler/platform/run_routes.py" "$ROUTES" "$MODEL" "$ROUTES/upstream" "$NEXT" --profile "$CAL/profile.json" --sha256 "$REVIEWED_DIGEST" --objective batch
~~~

在有已审核 key 和 profile 的机器上，可以离线重算 portfolio 选择。在获准的独占 SDK 窗口内使用 `execute`，入口先重新生成当前 key，再核对同一份校准。离线单测使用合成收据，无需 PyTorch、运行库或设备。

~~~sh
python3 -IB "$ROUTES/compiler/platform/portfolio_routes.py" replay "$CAL/key.json" --profile "$CAL/profile.json" --sha256 "$REVIEWED_DIGEST" --objective batch
python3 -Bs "$ROUTES/compiler/platform/portfolio_routes.py" execute "$ROUTES" "$MODEL" "$ROUTES/upstream" "$NEXT" --profile "$CAL/profile.json" --sha256 "$REVIEWED_DIGEST" --objective batch
python3 -B -m unittest compiler.platform.test_portfolio_routes
~~~

## PyTorch Module 执行与请求波次

[torch_resident.py](torch_resident.py) 把已校验的导出、常量和放置绑定到一个 PyTorch 推理 `nn.Module`。按规划分配张量租约、一次上传权重，每次 `forward` 显式上传 FP32 输入、同步提交整图并返回下载后的 FP32 Tensor。它校验 owner 线程和输入布局，退出时检查全部租约已释放、容量全数归还，再关闭 owner。路径使用原有 tensor ABI 1.0 和原 FP32 参考容限。

[run_workloads17.py](run_workloads17.py) 在同一已获准的窗口内新采 4 臂校准并逐值验证，再选路执行每臂 1、4、16 次实际 `forward`。每组以选中的放置、另一路径、另一路径、选中的放置排序。实测 `fw17pilot` 的 100 份输出包含 2,867,200 个 FP32 值，驱动任务为 PD0 1,300、PD1 650。三种目标均选 PD0，观察到的冷请求时间为 60.57/60.20 ms，ROWS 为 105.40/104.51 ms。四次请求的完整臂为 66.02/66.31 ms，ROWS 为 114.34/112.38 ms。16 次请求的稳态中位数分别为 PD0 1.133/1.100 ms 与 ROWS 1.105/1.124 ms。该组两顺序结果相反。

[run_joint17.py](run_joint17.py) 以 16 请求的热波次选择单端、分行或双副本，再冻结选择，执行含 13 个不同输入摘要的独立波次并保留 PD0 对照。双副本通过原 [ReplicaQueue](../../runtime/scheduler/resident_queue.py) 使用两个独立 owner，把下一请求交给先空闲的 owner，结果保留提交索引。两种顺序必须有同一严格胜者，否则保留 PD0。热波次测量包含队列提交、同步和最终回读，权重准备与 owner 退出另计。输入仍为固定形状 [32,896]，请求数与每域派发量可变。

实机 `fw17jointa` 选择双副本。两组 16-request 热波次中，双副本为 12.294/11.852 ms，PD0 为 21.667/21.493 ms，ROWS 为 20.686/21.224 ms。独立 13-request 波次向两域各派发 6/7 次，完成时间为 10.773 ms，PD0 对照为 17.642 ms。包括权重准备、预热和退役后，完整臂为 142.424 ms 与 83.296 ms。双副本独立波次的宿主 API 重叠为 7.141 ms。包含预热的 3,813,376 个输出值均满足原 FP32 容限。两域实际硬件任务为 1,391 和 780，实验结束后两个 owner 均已关闭。 [脱敏数值和时序证据](fw17-joint-evidence.json)

[run_crossover17.py](run_crossover17.py) 面向多波次常驻执行。每臂只初始化一次，在相同 owner 上连续完成每轮 16 请求。校准以两组反序比较中同时获益的最早波次数定义冷启动切点。热策略适用于目标 owner 已驻留权重的情况，分数只包含热波次。冻结两种规则后，使用 32 个独立 Qwen token 构造新输入，并在预先固定的 3 轮、12 轮预算分别执行选路和对照。

**常驻切点未通过独立数值验收。** `fw17crossa` 的校准通过，独立输入的首个 PD0 臂违反原 FP32 门槛。`fw17crossb` 保留完全相同的输入、放置顺序和误差公式，仅增加失败张量捕获。全部 972 个独立输入输出中，每次都有 9 个值越界。把行移位还原后，越界固定在第 490 列的第 5、6、7、11、13、15、18、20、21 行，索引从零开始。每个输入在两个物理域、单端以及双副本上的输出逐位相同。最严重的归一化误差为 1.88985 倍容差。两个窗口均完成 owner 退役。 [原样拒收和完成计数](fw17-rejection.json)

已知 SDK、worker 和导出图的组合在普通冷/暖规划中拒绝注册。此前通过的单端/双端及双副本样例仅接收各自已验收的输入和参考摘要。拒收回放默认以退出码 2 报告结果。CI 的自测模式要求实际拒收和六项篡改负控全部成立。

用同一份原始输入和权重做 CPU 对照时，PyTorch FP32、整图 FP64、仅最终投影 FP64 相对归档参考的最大绝差分别为 7.153e-7、9.312e-7、9.619e-7，均在原容限内。对任一单阶段模拟 FP16 或 BF16 舍入会产生跨多列的越界，未复现第 490 列的集中模式。SDK 的异常位于计算结果，现有最终输出无法定位到具体算子或内部累加格式。

~~~sh
python3 -B compiler/platform/replay_fw17.py --self-test
python3 -B compiler/platform/replay_joint17.py --self-test
python3 -B compiler/platform/replay_fw17_rejection.py --self-test
python3 -B compiler/platform/verify_workloads17.py "$PILOT_OUTPUT"
python3 -B compiler/platform/verify_joint17.py "$JOINT_OUTPUT"
python3 -B compiler/platform/verify_crossover17.py "$CROSSOVER_OUTPUT"
python3 -B -m unittest compiler.platform.test_crossover17 compiler.platform.test_joint17 compiler.platform.test_portfolio_routes
python3 -B -m unittest compiler.platform.test_fw17_locks
~~~

这些实机入口要求同次控制器传入两份独占硬件锁描述符。启动时核对文件身份，并在 Linux FD 信息中验证两份描述符各持有覆盖完整文件的 `FLOCK ADVISORY WRITE`。CPU 容器可用原 PyTorch 2.11.0+cpu、检查点和本地 mock SDK 包执行相同前向。双 owner 的版本使用已支持两进程的 mock worker。mock 计时不参与实机选路。

~~~sh
python3 -Bs compiler/platform/run_workloads17.py "$MOCK" "$MODEL" "$UPSTREAM" "$NEW_PILOT_OUTPUT" --offline
python3 -Bs compiler/platform/run_joint17.py "$MOCK" "$MODEL" "$UPSTREAM" "$NEW_JOINT_OUTPUT" --offline
python3 -Bs compiler/platform/run_crossover17.py "$MOCK" "$MODEL" "$UPSTREAM" "$NEW_CROSSOVER_OUTPUT" --offline
~~~

## 常驻 Q8_0 投影入口

[projection20.py](projection20.py) 接受框架已生成的类型化 KL1 步骤、容量、原 GGML Q8_0 权重范围和 panel 映射。传入 `Q8_0_STREAM16`、已核验的 [三位行策略](../../docs/research/rows17-three.json)、每域预算和模式后，入口调用原 W20 lowering，并返回原生计划和仍需上传的原权重。前填沿用三位激活合同，单行沿用 Stream16 双位激活及有序 FP32 归约。`auto` 按已测形状选用 M28 或分组 M1，其余可执行单行继续走 Stream16。

`candidate_catalog` 提供该计划选择的补充镜像和引擎映射。框架合并原有镜像，完成整个图的 data、guard 和 code 容量盘点，然后以 `fit` 核对每域预算。原生 owner 按现有入口负责图预检、原权重上传、调度、KV 状态、结果回读和退出。按完成的步骤检查 `plan.check`，并用 `plan.check_guards` 验证保护区。分组单行仍使用原 W8 + FP16 尺度平面，完整 65,280 列输出分片沿用 256 列 Stream16 尾部。 [M1 形状与计时合同](../../tensor/kl1_hpc_m1_grouped/README.md)

本入口在已归档的六步完整 Q8_0 模型上离线复核，常驻权重、状态布局、命令序列以及镜像与引擎选择均与原生入口一致。上面的 `torch.export` 实验继续使用 FP32 tensor ABI。标准 vLLM 的压缩张量导入使用独立的逐通道 W8A8 合同，W8A16 在线实验也有自己的 ABI。调度元数据回放与上游服务实测分别取证。 [vLLM 框架入口](../../frameworks/vllm/README.md)

调用 `lower` 时设置 `mode="auto"`、`candidate_directory` 和显式的 `graph21="compact"`、`"split"`、`"both"` 或 `"auto"`，即可使用 W21 投影策略。入口校验本图选中的镜像。`fit` 使用框架提供的最终常驻数据和代码预算，同时核对两代策略。`lower_auto` 继续执行 W20 的完整图预算搜索。 [双发单行编码合同](../../docs/research/hpc-m1-split.md) · [紧凑 M28 合同](../../docs/research/hpc-compact-contract.md)

~~~sh
python3 -B -m unittest compiler.platform.test_projection20
~~~
