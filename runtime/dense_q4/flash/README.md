# 公共 Dense runtime 的可选 Flash C 表

生产输入为 `include/k2rt_flash.h`、本目录 `flash59.inc` 与配套 Dense 源。两份 Flash 文件保留了提取前实际编入 Stack 的字节。默认支持 S256/512，`K2RT_LONG59_V2=1` 才加入 S768/1024。所有调用方与库需使用一致配置。编译位只定义形状边界，运行资格另验。原七参数命令仍可用显式旧输入做短版回放。旧 Dense 1.0–1.2 和 model 表保持原符号版本，独立表只新增 `k2rt_flash_get_api@@K2RT_FLASH_1.0`。没有 GGML、GROUP56 或设备镜像依赖。默认原 Dense 构建入口继续独立使用。直连 DSO 和 V2 图 DSO 属于各自部署选择，同一进程只装同一 Dense/Common 组合。

```sh
bash runtime/dense_q4/flash/build.sh \
  K2RT_ROOT COMMON_PREFIX XRE_PREFIX XDNN_LIB_DIR RUST_SO NEW_OUTPUT
```

需要 Linux C++17 工具链、Python 3.9+、公开 K2RT 源树、封版 Flash 源及调用方已有的 Common、XRE、XDNN 和 Rust `libk2rt.so`。Common/XRE/XDNN 的已验摘要随构建脚本检查，Rust 仍由调用者提供。构建不下载、不编设备源、不选择设备，也不执行生产 DSO 的设备入口。输出包含派生宿主源码、两个共享库及链接证据。原 `runtime/dense_q4` 文件只读，输入漂移会使派生失败。所有外部依赖路径由参数传入。

## 直接调用约定

1. Dense v1.2 表的 `base.open_device` 在既有受保护范围内打开 PD0、model 0、对应 BDF，`arena_bytes` 非零且按 256 B 对齐，`input_capacity=output_capacity=0`。Flash v1.0 的 `context` 只接已成功持有 arena 的 device-only Dense 上下文，确认同一 Common `&kunlun::runtime_mutex()`、当前 PD、进程及打开线程。
2. 通过真实 Dense `root_plan`/`root_acquire` 取得相应根，`root_view` 校边界。仅在合同范围内调用 `probe` 和 `run`，直接调用的已测入口使用五个 managed views，可共享一个根但 Y 不重叠。逻辑尺寸为单批、S256/512、M1–129，D/H/HK 为 128/16/2 或 64/32/4。描述符携带 Flash context generation 及实际根 token、offset/stride/span。纯 C 调用端仍需由自己的同 Common 宿主桥交付该 mutex 身份，表本身不提供从任意 C 进程创建该身份的方法。
3. 原封版 `flash59_policy` 继续门控，运行时默认关闭。选择固定 ROW58 原模式，关闭 KV57、WHOLE57、快路径、KV DMA、KV 元数据、解码、流水、TG_GROUP 和诊断。此次独立证据固定原正态 V2 及 TG58=0 的环境口径，未拉长到 S768/1024。封版 `BORROWED` 回调类型保留，由调用者的真实、可信 owner 在同一锁内证实分配与代次，不可在回调内重入、释放、提交或延长借用。此目录没有 GGML 的外部分配注册器或外部借用正向硬件资格。
4. `run` 是同步入口。调用前由宿主完成早先写入，不隐式接纳自建 stream 或其他 PD 的数据。只复用 Dense 原 control/default stream 和 Common 锁，未增加队列。`stats` 中切片来自 Common，ROW 核数是预测量。物理命令、放置、数值以及端到端资格仍由外层设备证据提供。

## 失败和清退

初次进入 Common 后，返回 false、异常或切片记账冲突都会记录首错并封住后续 Flash 执行。退根前后沿用原 v1.2 守卫及完成验证。有活根时 `close` 返回 BUSY，保持注册与已创建的 kernel。第一道 arena fence 失败时保留 kernel 和 handle，后续清退可重试。第一道 fence 成功后先撤 Flash 注册及代次，再 reset kernel，随后沿原 Dense 次序释放权重和 arena。若后半程失败，保留的 handle 只用于原 Dense 清退，不能重新注册或执行 Flash。需要 Flash 统计时应在成功退场前按该代次收取。新上下文的新代次使旧描述符失效，即使底层地址复用。

## 宿主测试

```sh
bash runtime/dense_q4/flash/test.sh \
  K2RT_ROOT K2RT_ROOT/examples/main59/flash COMMON_INCLUDE XRE_INCLUDE RUST_SO NEW_TEST_OUTPUT
```

测试只用 Common/XRE 的声明，链接真实旧 Rust pool 和原 `runtime/native_arena`，CPU 替身提供全部 Common/XRE 操作。动态依赖检查拒绝真实 XPURT、Common 和 GGML。先运行未修改的原 Dense 测试，再在派生 TU 上运行同一原套件、封版 C ABI 客户端及新增调用。新增覆盖 S256/M17、F32 Q 和不紧凑的 F16 mask、无 arena/部分打开、错线程/PD/Common、错误布局/重叠/伪借用、同地址的真实根代次变化、两段真实关闭路径和三种提交后失败。测试不构成设备或 GGML 图证据。

新增源采用 Apache-2.0。此目录不复制厂商头、私有依赖、Rust ELF 或已封 Flash 文件。
