# KL1 SDNN 紧凑矩阵实验入口

输入 X[M,K]、W[N,K]，输出 Y[M,N]。G=K/32，逐个输出列、逐个 K32 分组提供独立 binary16 尺度 [N,G]。K32 内有符号整数点积，组结果按尺度还原并顺序 FP32 累加。4 位相邻 K 的低位在前。模式 16、18、19 分别选择 A8W8、A8W4、A4W4。每次请求四个簇、每簇一个控制核。每组的 X 在 LM 外按 32 行补零，N 是 128 的倍数。X/W/scale/Y 和五个 u32 标量 M、N、G、mode、scaled 组成 ABI。Y 为行主序。无尺度的交替 1 与 1/2 配置仅供 block8 累加诊断。

* `layout.pack` 接收已量化的 i8 数组和 FP16 块尺度。`layout.repack_weights` 直接将 Q4_0/Q8_0 块重排为 W 和尺度字节串，保留原码和原尺度。Q4_0 转相邻半字节时改为二补码。
* `block.xpu` 为逐组实现，M≤32、N≤4096、G≤128。`panel.xpu` 一次装入一整块，要求有尺度且 M×G≤64。两者消费相同整数码。
* `digits.encode` 要求有限且归一到 ±127/64 内的 FP32 激活。单行 Q6 为 roundEven(64x)，消费普通整数码后须另乘 1/64。双行 Q13 为 q=roundEven(8192x)，hi=roundEven(q/128)，lo=q−128hi，先全部 hi 行再全部 lo 行。`radix.xpu` 通过同一权重块计算两半，分别乘 1/64 和 1/8192 后再施加块尺度。仅模式 16、18，有尺度，M≤16 且 M×G≤64。禁止将双行作为普通整数输入或宣称与浮点逐位等价。
* `choose.load_profile` 读取本机已复核的 metrics8 CSV 和独立 SHA。`select(Matrix(0,1,128,2048,18,'signed_codes'),profile)` 仅在相同 PD、形状和精度合同内按总驻留时间除以总提交数选择。双行用 `signed_q13_pair`。计时档案单独绑定设备、SDK 和驱动，环境变化需重测。未知项拒选。策略独立于设备授权和镜像准入，尚未挂接框架默认路由。

## 构建和执行

只读挂载 K2RT 到 /src，固定 P3 原件到 /pkg/sdk.tgz，另设可写空目录 /out。在断网交叉编译容器中分别运行本目录的 `bash build.sh`、`bash build_panel.sh`、`bash build_radix.sh`，每条需要独立 /out。三种镜像导出相同符号，必须按实际哈希绑定。准入需比对两次完整构建、解码和路径检查，再验证参数与资源。禁止用 `host.cpp` 直接放行新镜像。

K2RT 入口见 `examples/kl1_v04/sd8.py` 和 `backends/kl1/v04/README.md`。SDNN 显式开启，代码和数据均经 Rust owner。诊断 host 和带保护区读回用于独立验算。激活量化和打包仍在宿主，端到端评估须计入准备和搬运。实验用自写实现参考[原生 Q4 重排](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/src/q4-layout.cpp)与[N32 流水](https://github.com/UnagiDojyou/kunlunK200_lib/blob/6c71021078922324176dfb38540399474d442a65/kernels/native-q4/pipeline-n32.h)的布局思路。
