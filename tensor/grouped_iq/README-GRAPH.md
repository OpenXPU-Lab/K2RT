# 完整投影与单次热解码接入

此补充说明与本目录的 README.md 并用。原 README 的 SHA 已列入 fh1 构建记录。本页说明 64 个小块和实际 GGML 入口。所有命令从平台目录运行，S 表示 `src/tensor/grouped_iq`，E 表示 `evidence/grouped_iq`。控制目录需保持私有。仅现场负责人可在获准窗口执行现场命令，本地脚本不连接现场。

## 完整 M1 下投影

沿用 k5 镜像，把请求首字设为 64，经 1 次绑定、1 个流、1 次提交完成 8×2048 行。16 个工作核各持有本次投影所需的激活和表，在同一块权重分配内递进读取 64 个各含 16 行的 2,112 B 片段，每次写入独立的 64 B。工作核在整次投影中合计从全局内存读 2,206,720 B、写 65,536 B。4 个带护栏的分配大小为 3,328、7,360、2,162,816、65,664 B，完成后逆序释放。没有跨请求常驻承诺。

在独立窗口中，fh1/private 含 6 件。命令参数依次为 `k2rt-iq2-full audit iq2full`、另行审批的 `k2rt-iq2-full run iq2full`。零发射各方向 2,239,168 B，单次执行保留两次读回，合计 D2H 4,478,336 B。读回包括代码、原件和护栏。实际运行记录与抽样 256 字分开。CPU 用原分数对回读的 16,384 个字按槽序求和，对比历史 2,048 字。该求和在验证机执行。

```powershell
python -BS tensor/grouped_iq/full_review.py fr2
python -BS tensor/grouped_iq/full_build.py fh2 host
python -BS tensor/grouped_iq/full_audit.py evidence/device/iq2full-audit-01 audit fda2
python -BS tensor/grouped_iq/full_audit.py evidence/device/iq2full-run-01 run fdr1
```

full_audit 固定 fh1 六件和原始依赖，校验事件与实际地址并启动最多 16 个离线进程，按给定回执地址复算全部指令。可先另用新标签和 `--receipt-only` 做快速核验。快速检查不包含实际地址逐指令重放。fr1 模拟记录为 298,468,751 步，单核至多 18,829,979 步，完整投影和顺序归并都逐位吻合。

## 真实图控制包

| 包 | 控制目录 | 现场 Python 入口 | 行为 |
| --- | --- | --- | --- |
| GFX | E/g1/control | `/usr/bin/python3 -BS <control>/graph.py` | 单进程原 CPU 图，采集热解码原始输入、权重和 oracle，不提交加速器任务 |
| GFL | E/gl1/control | `/usr/bin/python3 -BS <control>/live.py` | 冻结身份和独立数值通过后才可单独申请，唯一子进程使用 fh1 成品，PD0 单次提交 |

两个包的启动目录均须为空，文件清单分别在 g1/files.json 和 gl1/files.json。沿用已核验的 Qwen P 环境与限制，包括双片模型和依赖身份、独占锁、双端任务及健康、服务恢复和既定内存换出保护。禁用额外重打包，沿用私有 mmap 图，不修改原 fork 或其它进程。驱动与服务门不在本控制包内实现。

冷、热各一次，13 个提示 token，4 个输出、3 个单行 decode。仅匹配第 0 层的第 4 次单行下投影。前 3 次属于冷请求。本顺序约束只对这组参数和本 fork 成立。前填仍使用保留原生分块优先级的 P 路由。参数变化、多会话或并发图不得套用本钩子。实际运行以 qwen/ 下捕获的原始 Q8_K、激活、权重、原始 vec_dot 输出、步长、PID、实际链接和 4 份词表为准。

GFX 保留原图 CPU 输出，必须核对 `summary.json` 的 `hook.matches_frozen`。如有差异，保存证据并停在此处，不得用冻结答案顶替新输入。GFL 的 `posix_spawn` 子程序先核验代码、填充、请求、全部权重和原生 oracle 的散列，异于 fh1 会在打开 SDK 前失败。子进程只读取运行时生成的三个数据文件。父进程观察子进程状态和实际 y.bin，仅在全部 65,536 B 与原生 oracle 逐位相等时向 dst 发布实收字节，留下 published.bin，所有线程过屏障后直接返回该算子。调试路径没有失败后转 CPU 或第二次提交。时延包含 CPU 原生 oracle、文件读写、子进程、初始化、审计回读和同步，不能解释为内核吞吐或整图已迁移。

## 私有离线核验

```powershell
python -BS tensor/grouped_iq/graph_pack.py g2
python -BS tensor/grouped_iq/hook_test.py gt2 capture --package g2
python -BS tensor/grouped_iq/graph_pack.py gl2 --attach
python -BS tensor/grouped_iq/hook_test.py glt2 attach --package gl2
python -BS tensor/grouped_iq/graph_review.py evidence/device/qwen-gfx-01/qwen GFX gfx1
python -BS tensor/grouped_iq/graph_review.py evidence/device/qwen-gfl-01/qwen GFL gfl1
python -BS tensor/grouped_iq/full_audit.py evidence/device/qwen-gfl-01/qwen run gfl2
```

最后三条按实际回传目录替换。graph_review 检查四行共 993,280 个词表字、原始 ID、权重映射、实际激活打包的 4,672 B Q8_K、独立标量解码和 16,384 个 native 输出。GFL 另核对父子 PID、XRE 事件、回读和下游发布。设备来源与双端任务由独立窗口证明。gt1、glt1 使用 4 线程模拟驱动、真实块和测试 SDK，错误权重在提交前失败，错误输出单次提交后失败，均无发布。

私有派生物只在 E 下生成，源码目录没有权重或抓取的二进制输入，未增加到公共安装规则。E/install-boundary.json 记录此前五个现有安装目录的路径和测试载荷摘要排查，未检出这些私有原件。此次检查针对已有目录和独立文件，不涵盖未来压缩包或嵌入后的内容。
