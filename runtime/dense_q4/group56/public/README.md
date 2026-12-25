# K2RT 原生连续 FFN 子图

FFN56 把三份已上传的 CommonQ4Weight、同一域的 CommonQ4Workspace 和 Kernel 作为借用对象。生产代码仅 [ffn56.hpp](ffn56.hpp)。它不获取锁文件、不创建设备会话、不上传权重、不走文件或 Python。调用方仍须持有 K2RT 对应进程、线程、设备、端点和工作区所有权。函数内部持有上游递归互斥量，返回成功时输出已完成。K2RT 负责调度和入场。上游库可能 abort，需按进程隔离。

## 接线

```cpp
namespace f = k2rt::ffn56;
f::Weights weights{f::borrow(gate),f::borrow(up),f::borrow(down)};
auto b=f::sizes(rows,ff);
f::Call req{pd,rows,x_generation,{x,b.io},{y,b.io},
            {g,b.temp},{u,b.temp},{h,b.temp},f::Mode::shared};
auto status=f::run(workspace,kernel,weights,req);
```

- 绑定时在 owner 保护内取权重代次。重传后重新绑定，权重未释放且同域。X/Y 形状 [M,2048]，G/U/H 各 [M,F]，均为连续 FP32 行主序、64 B 对齐、不重叠、容量单位字节。上例以实际已知足量分配为前提，适配端必须传真实字节数并核查端点、代次与所属域。禁止借用工作区内部临时区。不可把带行间距的 GGML view 当连续数据。输入写入或复用后用新非零代次。独占无在途的同域 workspace 和 kernel，期间不得并发改环境。对象、所有设备地址及强引用保留到返回。成功后即可重用 G/U/H，各层可共用这三块。
- F=5632/6144，1≤M≤512。G/U 权重 K2048 N=F 走 simple V7，Down K=F N2048 走 wave102。只接受 V7、W8_PP 默认逐行 SDNN 量化、原 Q4_0、原修复版 374 程序的合同。M1 保留原 V7 Q8 编码，PP 保留原 mode2。拒绝独立预打包 PP_W4/PP_W8、LOW55、改算序的 M1 方案。不要在本测试里变更 EVO 开关、量化设置或共享切分。
- A 为默认 original，三次独立 common_q4_matmul。B 为 shared，使用一次 common_q4_prepare 和两次 common_q4_matmul_shared，销毁快照后执行相同 swiglu 与 Down。只复用本次 X 编码。两臂用上游连续 F32 行步长 4F 字节，默认 XDNN swish 后 mul。若预先固定 KUNLUN_XDNN_SWIGLU=0 则两臂都用原 kunlun-swiglu 的 CL expf 路径。两合同不能互作逐字基线。独立 Gate/Up 结果保留，禁止原位别名。
- B 每次少一份 X 量化，公共 prepare 自身有一次等待。原 API 级稳态 A 有 4 次同步返回，B 有 5 次，包含内部 SDK 等待的物理计数应由主线另核。无重叠声明。状态非 ok 则丢弃全部结果，禁止失败后自动切换或继续图。尤其是共享 up 或 SwiGLU 拒绝前可能已有成功写入。实际 PD、指针和不可见内部分配的归属仍由调用方保证。

## 复现

Linux x86-64、GCC12 C++17，K2RT 含 runtime/dense_q4、native_arena、admission 和 [Common 固定构建输入](../../../../tools/hpc/common/build-inputs/)。先核准主线 Rust libk2rt.so 和原生库身份。KL 为含 include 和 lib 的安装树，RUST 为含 libk2rt.so 的目录，OUT 是空目录。SDK 用上游 XRE、XDNN、CXX 环境。

```sh
bash test.sh "$KL" /tmp/mock-ffn56
bash build.sh "$R" "$KL" "$RUST" "$OUT"
```

脚本拒绝未修复的组合镜像。bench.cpp 仅测试时编入原 dense_q4.cpp 和 Native Arena，借用上游 native55.cpp 工具和相同 Rust 池，不另起设备运行时。不要与第二个 dense_q4 实例同进程加载。仅用 --abi、--plan 不打开设备。test.sh 使用真实头文件与合成标记运算，覆盖双域、两宽、7 个 M 的 28 正/240 负检查，不模拟硬件算术。此处本机断网双编 ffn56 SHA256 为 d7f6fc9b4aa5c769c818f04b493012619040c592391f1dd98fdb0e90aa05e053，EVO55 主机库 251c4474…，Rust 库 0de64c1a…，两份构建相同。

## 仅授权现场验证

在主线独占准入、路径和原件 SHA 核验后，由原控制器设置四个实际已加载 DSO 的绝对规范路径 DENSE54_LIBRARY_REALPATH、DENSE54_XRE_REALPATH、DENSE54_XDNN_REALPATH、DENSE55_K2RT_REALPATH。原生池限定 PD0 和 model 0，PCI 格式为小写完整 BDF。先在同一原始层提取对应 G/U/D 三份 GGUF Q4_0 字节，每份均为 18×2048×F/32 字节，以及 FFN 的真实归一化输入 X。程序不修改输入。每次使用新的输出前缀。

```sh
ffn56 --plan "$F" "$M"
ffn56 check "$PCI" "$F" "$M" "$G" "$U" "$D" "$X" "$CHECK_PREFIX"
ffn56 timing "$PCI" "$F" "$M" "$G" "$U" "$D" "$X" "$TIMING_PREFIX"
```

check 执行 AB，各投影都在设备，最后 D2H 验证 G/U/H/Y 全部有限、逐字相同、X 原值和各区 guard、三次调用、B 的 1 次 prepare 和 2 次共享投影，关闭后输出 A 的 .gate.f32、.up.f32、.h.f32、.y.f32。任一错误整次拒绝。独立 CPU/原图对照由主线对同输入文件另做。只有诊断通过后才可计时。timing 禁探针，执行 AB 预热和 ABBA+BAAB，最后只保存 .y.f32。events 为整次 run 纳秒，含提交与同步。每次前后写毒、整区读回和校验均在计时外，这些操作会影响缓存，不能视为真实持续推理或整图成绩。打印的 input_ns/read_ns/poison_ns 分开统计。实际窗口还需主线核三域健康、发射、峰值、释放和恢复。M512 F6144 的原始 arena 为 67375104 B，含五个端点、三权重和双侧守卫，不含 workspace、厂商上下文、额外权重尺度与其他分配。启用 EVO 需单独测量并重新规划。

本增量按 Apache-2.0。K2RT 直接引用既有源码，保留原始版权和许可。依赖 [UnagiDojyou/kunlunK200_lib 1fbe0d8c](https://github.com/UnagiDojyou/kunlunK200_lib/tree/1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40) 的公共定义与原算子，保留 [MIT 许可](LICENSE.kunlun)。无设备镜像、SDK 或模型。
