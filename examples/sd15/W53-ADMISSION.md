# SD1.5 W53 镜像准入

W14 已在物理 PD0 真机执行带外置准入的七图同窗比较。该窗口逐个核对五个镜像的独立复建证据、入口、上传补齐区与实际路由，并确认固定发射清单和 26 份输出文件。下文的默认旧构建入口继续要求显式提供审核证据。 [W14 结果与离线回放](../../docs/research/sd14.md)

## 构建并运行 W14 接管路径

调用方准备有授权的 W53 U-Net 和 W6 VAE 原始归档、两份独立构建的 W53 镜像、昆仑 SDK、兼容的 Rust `libk2rt.so`、固定 SD1.5 检查点及参考输入。两份镜像目录各包含 `resident`、`pipeout`、`fullhead51q`、`batched47`、`natural` 的 `.bin`、`.entry` 和 `.linked.elf`。归档中的源码和 tokenizer、编译所得程序、SDK、镜像及检查点按各自许可留在调用方工作目录。 [归档身份](import_sources.py) · [外部依赖许可](../../THIRD_PARTY_NOTICES.md)

从 K2RT 根目录执行导入和构建。第一条命令需要新的工作目录。第二条命令在无设备节点的 Linux 构建环境运行，`BUILD_SDK` 使用 `xtcl/include`、`xtcl/so` 与 `xre` 布局。

```sh
python3 -B examples/sd15/prepare_provider.py "$ARCHIVES" "$REVIEWED" "$REBUILT" "$BUILD"
bash examples/sd15/build_provider.sh "$BUILD" "$BUILD_SDK" "$RUST_DSO"
```

转换器先核对独立镜像字节、链接 ELF、函数入口及零补齐区，再变换固定源码。构建检查生成源码和二进制摘要、原 Rust owner、SDK 依赖与 `ldd -r` 结果。导出的 U-Net、VAE、Rust、native arena 和 pointwise ELF 在本轮无设备复建中与 W14 实跑构建逐字节相同。Python 宿主从调用方读取模型与参考目录，四项 CLIP 和采样输入仍须精确匹配。默认使用设备 Euler，导入时传 `--host-euler` 可生成宿主 Euler 对照。

在实际测试平台，由授权控制器核对驱动、设备空闲状态和原有服务，并传入两把硬件锁的路径和继承描述符。进程继承 `SD14_LOCK1_FD`、`SD14_LOCK1_PATH`、`SD14_LOCK2_FD`、`SD14_LOCK2_PATH`。使用包含 Torch、NumPy、Pillow、safetensors 和 tokenizers 的本地 Python。下面的 `UNET_REF` 与 `VAE_REF` 分别直接包含 `weights.tsv`，`CLIP_REF` 包含固定请求的 `prepare.json` 和 `context.bin`。

```sh
python3 -B examples/sd15/run_provider.py "$BUILD" "$OUTPUT" \
  --checkpoint "$CHECKPOINT" --unet-reference "$UNET_REF" \
  --vae-reference "$VAE_REF" --clip-reference "$CLIP_REF" \
  --xdnn-libdir "$XDNN_SO" --xre-libdir "$XRE_SO"
python3 -B examples/sd15/w53_review.py --provider-output "$OUTPUT"
```

运行入口核对 W14 使用的模型、参考文件、运行时 SDK、导入镜像及动态链接，再执行固定文本、种子 20261109、512 × 512 和 20 个 Euler 步。物理域固定为 PD0。测试控制器继续持有锁并观察健康、退出及归还。`SD14_OWNER_HELD` 表示设备工作完成状态不明，控制器保留进程及租约供现场处置。应用复查覆盖 26 个文件、20 步、两 worker 的完结日志及 FullPV、CrossPV、GEGLU、卷积和 Euler 计数。复查宿主 Euler 对照时追加 `--host-euler`。物理队列和设备空闲的复核来自控制器收据。 [七图实机边界](../../docs/research/sd14.md)

## 历史构建入口

`build.sh` 从原 W53 和现有 device-sampler 两个已固定源派生宿主程序。轨迹在选择 PD、构建 Engine 或预加载权重之前检查五组真实使用的外置二进制和入口文件。已核验的宿主快照随后传给原 SDK 注册构造函数。检查覆盖文件类型与精确长度、实际字节 SHA、入口、编译证据、路由和完整补齐区。早期档案只记录文件身份，默认入口在未提供审核证据时停止在设备操作之前。

SD1.5 的临时区使用 K2RT native arena。代码分配、模型权重和外置算子发射归 W53 SDK 桥。SDK 内部算子的公开复核范围包括现有入口、动态链接关系和运行计数。

三个历史种子 20261109 的请求按原 W53、K2RT scratch、K2RT scratch 加采样算子分别复算。四份输入、二十步 latent、VAE FP32 输出和 PNG 全部逐字节一致。FullPV、CrossPV 和 GEGLU 计数为 1440、640、320。三笔历史轨迹分别为 8755.529、8726.918、8753.711 ms，进程到 PNG 为 12.117、11.948、12.380 s。历史样本与当前准入二进制的执行结论独立。

`python3 -B examples/sd15/w53_review.py ORIGINAL_DEVICE_EVIDENCE` 复算清单和三份请求原件。独立的 `w53_test.cpp` 以已归档 KL1 q2 字节验证宿主读取逻辑及拒绝缺编译证据、入口、域、阶段、形状、补齐区不匹配等反例。该测试只链接 libcrypto 和系统运行库。

## 接入独立后端

[`provider_admission.h`](provider_admission.h) 提供无需 SDK 头的固定 W53 准入接口。调用方从独立核验的 linked ELF、KERNEL、入口符号和完整上传摘要生成 `ReviewedImage` 表。`bind()` 对五个镜像逐件建立只读快照。所有镜像绑定后，后端在每次提交前用 `admit_dispatch()` 核对真实物理身份、图阶段、入口、形状、参数字节和限额。Resident softmax 与 reverse QK 在固定图中只绑定。全注意力、交叉注意力和 GEGLU 的发射限额依次为 1440、640、320。`contains()` 用于检查已由分配所有者确认的范围，`complete()` 检查固定发射清单。

外层调用方仍持有硬件租约，负责装载同一份已核验快照，验证设备分配、处理 SDK 错误并保留完成不明的工作。公开接口的默认旧入口继续要求显式审核策略。完成检查要与设备围栏、路径计数和独立输出验证一起使用。 [范围与等待接口](../../runtime/native_arena) · [CPU 负控](provider_admission_test.cpp)

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror examples/sd15/provider_admission_test.cpp -o /tmp/w53-provider-admission
/tmp/w53-provider-admission
```

外置镜像持有者可以从两次独立的授权构建生成固定图准入表。依次传入五个外置文件前缀，CPU 探针检查每个不可变上传快照、用于分域派发的合同和限额。探针只依赖 libcrypto，不打开设备。

```sh
python3 -B examples/sd15/provider_manifest.py "$reviewed" "$rebuild" > "$scratch/w53_reviewed.h"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Iexamples/sd15 -I"$scratch" \
  examples/sd15/provider_bind_check.cpp -l:libcrypto.so.3 -o "$scratch/provider-bind-check"
"$scratch/provider-bind-check" "$reviewed/resident" "$reviewed/pipeout" \
  "$reviewed/fullhead51q" "$reviewed/batched47" "$reviewed/natural"
```

构造 `w53::FixedProviderAdmission admission(w53::reviewed_images)` 后，调用方将 `bind()` 返回的原样快照交给持有租约的已审核 SDK 程序。图执行端在每次发射前传入精确的设备身份、入口、PC、阶段、形状及参数长度，另以已确认的租约检查参数所指设备范围。五组外置镜像、模型权重和 SDK 由调用方按原许可准备。
