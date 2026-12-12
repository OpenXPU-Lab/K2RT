# K2RT v0.4 性能证据工具

工具离线读取控制器收据和已回收原件，无设备、SDK 或远端依赖。以下命令从性能工作副本根目录运行，`verify.py` 与测试需要 NumPy。

```powershell
python -B tools/perf_chain/analyze.py evidence/perfbase01/receipt.json evidence/perftrace01/receipt.json --json evidence/analysis/chain.json --markdown evidence/analysis/chain.md
python -B tools/perf_chain/compare.py evidence/perfbase01/receipt.json evidence/perfsplit01/receipt.json --json evidence/analysis/delta.json --markdown evidence/analysis/delta.md
python -B tools/perf_chain/verify.py evidence/perfsplit01/receipt.json --baseline evidence/perfbase01/receipt.json --cpu ../k2rt-v03-20261212/machine/restore-check/prior/float64 --json evidence/analysis/tensors.json --require-bitwise
python -B tools/perf_chain/matrix_audit.py evidence/perfmatrix01/receipt.json --json evidence/analysis/matrix-audit.json
python -B tools/perf_chain/tuning_cache.py qualify evidence/perfmatrix01/receipt.json --json evidence/analysis/qualified-tuning-cache.json
$env:PYTHONPATH = (Resolve-Path src).Path
python -B tools/perf_chain/plan_audit.py evidence/perffuse01/receipt.json ../k2rt-v03-20261212/evidence ../k2rt-v03-20261212/machine/restore-check/prior/float64 evidence/layout
python -B -m unittest discover -s src/tools/perf_chain -p 'test_*.py' -v
```

`analyze.py` 先核对窗口状态、原始队列增量、清理及数值通过标志，再计算分阶段时间。逐算子数据来自完整 `events.jsonl`，控制器 stdout 尾部适合查看退出信息。每组使用执行域、符号、ABI 标量和视图长度；分组比率使用同一个逐条同步 case 的应用时间。逐条同步在 fanout 中会改变等待位置及两个队列可并行的条件。

原依赖时间线保留原 Wait 与跨域复制。波次报告同一开始到结束的墙钟及组内发卡列表，桥接组报告多条连续复制及两个 SDK 传输腿。两个独立请求的吞吐用两条 worker 请求起止的时间并集和总提交 token 数计算。

`application_ns` 包含输入准备与上传、提交与等待、结果下载与处理。`launch_ns`、`wait_ns`、显式 host staging 的两条 SDK 传输腿是提交区域的子区间。SDK 等待包含尚未完成的设备工作和同步。调度、设备执行、设备空闲和总线物理字节需要额外测量。尾同步明确保留应用外层、执行残差和可辨识的传输子区间。对缺少执行快照的跨 PD 调用，工具给出复制两腿的区间界限。

逻辑 `copy_bytes` 按一次域间交付计量，H2D 和 D2H 各包含一条传输腿。按 ABI 和形状累计的 Q8 权重字节是调用层操作数，涵盖重复调用，视图字节还可能包括保留范围。采样 HBM 峰值受采样间隔限制。

`compare.py` 显式报告计时模式、硬件与采样协议、路由和工作负载的差异，保留每个样本的计时及分母。真实 TTFT 用请求起点到首 token 就绪。解码就绪差用首末 token 的时间差。历史收据的应用预填区间与解码应用求和另保留。独立进程的差分属于观测量，统计判定需要交错配对。

`plan_audit.py` 用本地应用的 `prepare` 重建正常尾同步 `single-last` 命令，从匹配本次收据 SHA-256 的命令中提取各步各方向的复制次数和字节。计数对象是编译器 `Copy`，提供方内部分块以 SDK 实际记录为准。

`verify.py` 从 `evidence/TAG/runs/CASE/output` 重新读取记录中的 NPZ，凭收据哈希核对原件。对冻结的 v0.3 CPU float64 参考按相同词表和对应行重算相对 L2、top1 和有序 top5。整模型支持按 FP32 的位模式和同一步基线全部重叠行直接比较，`--require-bitwise` 要求全面覆盖双方行数且无差异。层诊断另复验捕获张量。混合请求使用 `--cpu-b` 提供独立的 B 序列参考，同时对 A 序列做位级核对。审计于任何无效 case 返回非零退出码并保存已识别的故障。

## 实测候选缓存

`matrix_audit.py` 核对驻留样本的原始队列发卡、清理、输出验证标志和完整 stdout 哈希，通过独立实现按固定 F32 顺序重建通用矩阵 oracle。各轮每份输出经设备 runner 逐字对照，记录保留启动到等待的宿主墙钟。

`tuning_cache.qualify(receipt_path)` 生成只读 JSON 快照。`select(cache, context, max_weight_payload_bytes=...)` 返回下一轮实测顺序。`context` 使用快照条目中的 `context` 结构，由调用者根据当前设备、镜像、算子及测量环境填入。键包含启动身份、PD、SDK、驱动、精确 n/k/token/pitch、算术类型、逻辑及物理布局、镜像及独立复建评审哈希、运行器/提供方哈希、单发预算、驻留计时协议和 fixture 哈希。

对齐热轮后，某候选的所有轮次耗时均不超出另一候选、常驻字节也不超出，且至少一项更优，才筛除被支配项。剩余项按中位数排序并查常驻权重字节预算。环境、shape、pitch 或其它上下文变化时返回空，交给调用方按当前形状实测。候选表用于安排新试验，新的实际性能结论需依据新试验收据。
