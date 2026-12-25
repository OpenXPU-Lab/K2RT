# GFX 新输入的 FH2 和 GL2 离线复核

**当前整卡 HOLD。不得上机、提交任务或把此包加入公共安装。** 本页的状态覆盖原 README 和 README-GRAPH 中的现场准备说明。证据目录均在 evidence/grouped_iq 下。旧身份与诊断失败单独保存。

| 路径 | 实际证据 | 边界 |
| --- | --- | --- |
| H1，T=1 | 历史冻结样本 8×32，现场 24 事件零发射，随后单次 34 事件，256 个字逐位通过。da1 与 dr1 独立核验，双端任务分别为 [0,0] 和 [1,0] | 唯一实际在设备做过算术的本算子样本 |
| FH1，T=64 | 历史冻结样本 8×2048，现场零发射，fda1 仅验身份、地址和回执。fr1 离线逐指令通过 | 无现场计算结果 |
| GFX | 原 CPU 图热解码第 1 次 L0 M1 投影，gfxabi/graph.json 记录实测步长、进程、4 个词表和实际 SHA | 仅捕获，无设备提交。旧 GL1 输入身份不适用 |
| FH2 | 同一 k5 镜像。新原始块、Q8_K 和原生 oracle 在 gfxdata。fr2gfx 记录 298,468,583 条顺序指令和 16,384 个精确 FP32 字。fh2 和 gfxmock 使用测试 SDK | 纯离线。未得现场零发射或单发结果 |
| GL2 | 最终离线候选 gl2c/control，20 件，见 gl2c/files.json。gl2t2 含测试驱动的四线程和子进程回滚验证 | 原现场 GGML 新版本程序未构建或执行。下游观察点仅经模拟验证 |

## 为什么重做输入绑定

历史和 GFX 的 2,162,688 B 权重相同，4,096 个 FP32 激活中有 3,942 个数值不同，最大绝对差 7.152557373046875e-7。两份输入分别用同一独立量化参考重算，每份 4,672 B Q8_K 均完全对应。16 块中的 12 块因峰值变化导致尺度最低字节变化，整数编码和所有块和均相同。两次原生输出的数值有 14,319 个不同，最大绝对差 1.1920928955078125e-7。没有放宽任何阈值。

gfxdata/comparison.json 按槽列出各个变化的峰值和尺度。参考先将 -127/峰值舍入 FP32，再将其倒数舍入 FP32。相同规则复原了两个样本的全部字节。gfx_elf.sh 对两份实测 libggml-cpu.so.0 作静态反汇编，quantize_row_q8_K 及其 generic 入口都跳向 quantize_row_q8_K_ref@plt。实际 libggml-base.so.0 的散列以 evidence/device/qlibs.json 为准，本地无该身份的文件，不能断言其内部机器指令。两份 libllama.so.0 的 .text 完全相同，.rodata 的差别仅为构建路径。未定位更上游激活差异的单一原因。

## 新身份与回滚

- FH2 固定新请求 5d2def2c…、原块 fdc12831…、新结果 1e710d74…，成品 c8feb714…，与 FH1 分开。完整镜像 SHA 仍为 e983b3ae…。gfx_bind.py 对 64 组非法尺度和 12 个合法但陈旧的尺度作负控。
- GL2 候选直接从热图接收原生激活、权重和原生 oracle，子程序提交前逐项核散列。与 GL1 相同，错误权重、错误尺度在测试 SDK 中均为零提交。错误读回只调用一次，三者均无回执和下游发布。测试驱动使用真实 GFX 压缩块，宿主模拟四个工作线程。图分支只允许单个串行请求的第 4 次匹配，冷请求 3 次 M1 后的第 1 次热 M1。
- 新 observe.inc 为真实图保留 ffn_moe_weighted-0 和 ffn_moe_out-0 的读取点。按原始返回的 16,384 字、8 个实际分数检查逐项乘积与按槽加和。已有 GFX 没有保留这三个下游张量。gl2t2 的路由分数是测试驱动合成的二进制分数，不能作为实际 GFX 归并证据。
- 旧 graph_review.py 按历史图与 P 的路径相关库 SHA 检查，遇到 GFX 会拒绝。改用独立的 gfx_abi.py 对已归档 GFX 进行核验。未来新构建的 ABI 和依赖仍需单独审核，未预授权。
- 此包只含离线核查器、受限候选、固定证据与测试载荷。它不包含模型或 SDK。完整重新编译依赖原工作区的冻结工具链、只读原件、CPU 依赖与原始 GFX 目录。

## 本地重放

从私有归档解压后的根目录运行以下两条纯 Python 命令。新标签不可与已有目录重名。前一条使用最多 16 个本地工作进程，后一条核对已记录的替身回执，无设备动作。

```powershell
python -BS tensor/grouped_iq/gfx_review.py check01
python -BS tensor/grouped_iq/gfx_audit.py evidence/grouped_iq/fh2/mock/iq2full-run run check02 --receipt-only
```

完整工作区另可在禁网容器内重建。gfx_bind.py 已生成 gfxdata，直接用现有目录。若归档需再次生成，请先在全新的输出根复建，不能覆盖既有记录。

```powershell
python -BS tensor/grouped_iq/gfx_abi.py evidence/device/qwen-gfx-01/qwen GFX check03
python -BS tensor/grouped_iq/gfx_build.py fhcheck host
python -BS tensor/grouped_iq/gfx_package.py glcheck
python -BS tensor/grouped_iq/gfx_hook_test.py glchecktest attach --package glcheck
python -BS tensor/grouped_iq/gfx_elf.py elfcheck elf
```

gfx_package.py 的上游身份仍指向已有 FH2 和 GL1。任何变更应先以新标签核对编译件和派生源码。gl2、gl2b 和 gl2t 为中间调试，不作为准入材料。
