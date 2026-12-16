# MOE51 · IQ3_S 同专家 M8 和 M16

本增量基于 K2RT 的 MAIN45 常驻权重与 Native17 接口。它提供两条入口，分别用于单个投影和完整动态 Top8。各入口的证据范围不同。

## 断网复建

在本目录以 Linux x86-64、Python 3、Bash、GCC/G++ 11、binutils 和可写临时目录执行。保留 LF 行尾。模拟不依赖驱动和模型。构建共享库需提供与 K2RT_Q414_1.0 对齐的 Native17 库。复建 KL1 镜像另需本地工具链包。所有输出目录应为新目录。

```sh
bash test.sh "$K2RT_ROOT"
bash build.sh "$K2RT_ROOT" "$NATIVE17_SO" out
bash build_images.sh "$K2RT_ROOT" "$SDK_TGZ" images
python3 -IB stage_audit.py "$K2RT_ROOT/examples/main46" audit
python3 -IB test_audit.py audit/audit_rows.py
```

- `test.sh` 核对清单，跑独立投影模拟，再用真实 resident 和分组代码连接模拟设备，覆盖 17 层、双域、非连续命中、尾批、修复及失败不提交。模拟中的时间无设备意义。
- `build.sh` 生成 `libwide46b.so` 及 `libk2rt46.so`。要仅提取五份接入源码，运行 `python3 -IB resident/stage.py "$K2RT_ROOT" dispatch stage`。保留原 MAIN45 其它依赖和 MAIN46 M4 镜像。
- `build_images.sh` 引用 MAIN45 的 gather 和 scatter、公共头与工具，双建并核验 ELF、原始代码、加载字节。使用 `images/loaders` 内按 CL 64 B、SDNN 256 B 补齐的 .bin。主体新增 append、mac8、fold8、mac16、fold16，另两项复用。W4 DS 组织沿用 W13 设计，原 MIT 声明见 W13-LICENSE。
- `stage_audit.py` 从固定版本的 MAIN46 生成独立的图侧计数和审计脚本。将新 `graph/apply46.py` 用在新建的 MAIN45 图源码上。审计总量按原 head 加 MoE 组合，包含 GDN 等其它算子的图另行合账。

## 调用合同

`wide.h` 的 `k2rt46_wide_v1` 借用同域同代 Native17 会话、只读专家 WSD、预编码 Q 和 AR、独占的 X、分组 AR、P、Y 与各行目的视图。五柄依次为 gather、append、该宽度的 MAC、Fold 和 scatter。调用者保证同一专家及合法激活，直至等待结束。每四行一次聚集或追加和一次散出，整组仅发一次 SDNN MAC 和一次 CL Fold。失败不消费输出，按 retire 标志撤销会话。

权重为 W4/S/D 146 B 每 256 权重的无损常驻布局，GU 为 Gate 512 行后接 Up 512 行，Down 为 2048 行。K32 有符号点积 P 与 Q8_K 整数和 R 按 2P+R 还原，乘奇数尺度后按原 K256 顺序折叠。仅接收 [-127,127] 激活码，拒绝 -128。组内不共享不同行的 Q、R 或浮点尺度。M16 的 Fold 在同一发内分段处理。P 存入工作区。

`resident/rows46.h` 的 `k2rt46_top8_rows_v1` 保留旧会话、参数与同步行为。宿主传入逐行 8 个不同 ID、对应归一化系数及 2048 个浮点激活，输出仅在全调用成功后提交，失败关闭会话。每 16 行内按原专家出现顺序取 M16、M8、M4 和 M1 尾数，按原路由槽位还原。内部调度器 ABI 2 使用完整 16 项表，旧表不可混用。保留 GU 编码、GU 投影和门控、Down 编码、Down 投影和合并四段等待及 H/Q 检查。该入口包含主机传输，各行正常上传 8256 B、下载 60736 B，每个需修复 H 的行额外上传 16384 B。

每小批成功发射数为 `36R - 8G4 - 20G8 - 44G16`，等待 4 次。每域 104 MiB 工作池，较 8 行版多 48 MiB。相对原 M4 分组新增 5 个程序槽及 26880 B 加载字节。原 Native17 每域 32 个程序槽，启动前核对组合总数。不要仅按代码 SHA 合并不同 ABI 的句柄。

## 验证范围

DEVICE 仅覆盖第 7 层专家 138 的四项独立投影。将真实不同步骤的激活按专家重新分组，Down 的输入由同序参考计算。设备侧聚集到散出之间无宿主复制。每项仅一次精度测量，计时包括提交和末次等待。未计 Q8_K 编码、SwiGLU、整层合并或诊断读回。

| 行数 | 投影 K×N | 发射/等待 | µs | 原压缩字节计一次 GB/s | 同序字差 |
|---|---|---|---:|---:|---:|
| 8 | 2048×1024 | 6/1 | 521.834 | 1.727 | 0 |
| 8 | 512×2048 | 6/1 | 247.771 | 1.818 | 0 |
| 16 | 2048×1024 | 10/1 | 988.353 | 0.912 | 0 |
| 16 | 512×2048 | 10/1 | 428.442 | 1.052 | 0 |

原压缩分子分别为 901120、450560 B，常驻 WSD 实为 1196032、598016 B。逐行等效口径再乘行数，不能解读为物理 HBM 带宽。实测独立窗绑定后占用 16384000 B，240 次整区读回通过。证据摘要、原始计数与输出哈希见 device51.json。17 层动态入口仅完成 BUILD 和模拟联测，需单独整图实测。
