# K200 双 PD 分类调度

## v0.1 公共 Python 调度

安装图工具后，`run_auto.py` 通过原 `open_queue` 在创建所有者前完成选路。容量只够一域时只用该域。冷启动、无校准或负载不符时保持单域，不填写价格。两域可用且校准覆盖同一整批时，单副本和双副本仍须通过原双顺序规则。两顺序冲突或并列时只允许原单域。Registry 按整批墙钟纳秒的上中位数比较，`decision.portfolio` 保留所选记录，不再乘请求数。该数字不能用于单请求延迟或分行图。

新采集绑定队列、校准器、执行器、导出及选择源码。SDK 入口要求核准的文件摘要、同一计划和有效的单副本峰值。旧采集可继续使用 `verify_replicas.py` 核对原结果，不能重标成现行校准。

`auto_queue.open_queue` 的常驻副本入口接受原来的位置参数元组，也接受
`PriorityRequest(args=(...), priority=7)`。批内数字大的优先，同优先级保留提交顺序，
返回值仍按调用者原始输入顺序排列。每个 PD 使用独立所有者线程。多请求在两个
独立 lane 同时运行，并发调用、统计和关闭在同一队列内串行准入。一旦 lane
执行失败，队列停止接受后续任务并等待已接受任务结束。硬件 profile 的准入逻辑
保持原有合同。

`runtime.scheduler.chain.plan_chain` 接受两端容量、外部保留、健康、可用时刻及
连续算子阶段的权重、状态、工作区、输入和输出字节。它在单域及两种方向的连续切点
中选可行计划，按需核对驻留和阶段 PD 亲和性。每个域单独按 64 B 分配粒度计高水位。
提供 `HostLink` 后才允许跨 PD，按实际边界字节每块先 D2H 再 H2D，两腿及固定
开销分别计入链路。调用方可另外提供 `HostIO`，逐笔计入冷权重上传、入口上传和
末端回读。没有 `HostIO` 时这些时长为空，已有权重仍能在计划中省去上传字节。

`ChainQueue` 在相同的所有者线程机制上执行一个已声明的连续链。调用方显式提供
后端、两个独立域及 lane 工厂。lane 的 `allocate`、`write`、`read`、`clear`、
`execute` 和 `free` 返回时必须已经完成相应操作。设备地址留在所属 lane，跨域只
传经过界限检查的宿主字节。权重在同一队列可驻留，键受内容摘要绑定。请求状态及
临时对象在调用结束时释放。模糊完成故障关闭整条链队列，受影响域保留现有引用，
已证明安全的域正常清理。多个图调用串行准入，单图跨域流水线阶段顺序执行。任意
DAG、张量并行归约、跨请求 KV 持久化、设备事件和 P2P 尚未接入此合同。

```python
from runtime.scheduler.chain import DomainBudget, HostLink, Stage, plan_chain

budgets = (DomainBudget(960, reserved=64), DomainBudget(960, reserved=64))
stages = (Stage("project", 130, 200, 80, 70), Stage("output", 130, 200, 80, 70))
link = HostLink(48, d2h_bytes_per_second=800_000_000, h2d_bytes_per_second=600_000_000)
plan = plan_chain(budgets, stages, 130, host_link=link)
assert plan.domains == (0, 1)
```

在源树执行 `python -B -m unittest discover -s runtime/scheduler -v` 可运行
独立地址空间双 PD、跨域搬运、容量、驻留、并发和故障负控。旧分类脚本的 SDK
构建相关用例在未提供相应证据时跳过。以下章节记录已有固定分类部署路径。

每个工作进程用编译时固定的 PD，独立核对当前 PD、PCI 0x100 和型号 0。调度器验证进程号和设备身份后分配工作。每个进程每次接收一个样本编号与 64 B 像素，通过原生 KL1 双投影计算，返回原始中间量、分数和所有者状态。只有宿主字节经管道交换。没有跨 PD 指针、P2P 或隐式 CPU 回退。任一端失败，停止发送下一批，关闭输入，让仍在执行的工作自行返回，保留失败证据。完成状态未知时仍需由外层设备窗口隔离。

规划函数先检查已授权的物理字节预算 8000 B、传输类型和硬亲和性，再按现有排队数加新分配数最小化负载，同负载优先就近使用已缓存输入。命令行的独占窗口初始队列为空，输入都从主机发出，缓存为空。容量为准入额度，不代表查询到的物理空闲 HBM。模型权重在每个工作进程的宿主内存加载一次，每例在卡上单独申请七个槽、上传、等待、完整代码回读、执行、回读、守护区检查、回收。现有图 ABI 不支持跨请求复用这七个槽，池的常驻权重和复用指标独立验收。

## 重建与回放

在源树根目录，用 Linux x86-64、Rust 1.85.1、GCC 11、Clang 14 和 Python 3.10+ 执行。VENDOR 包含 xtcl/include 和 xre。PROFILE 为已审计的默认布局构建，含 qimages.h 和 libkl1hal.a。OUT 是新建空目录。原始数据来源和许可见手写数字样例。

~~~sh
bash runtime/scheduler/build.sh "$VENDOR" "$PROFILE" "$OUT" "$OPTDIGITS_ZIP"
~~~

入口核对 SDK、镜像和链接档案哈希，重建 Rust 和两个原生进程，使用独立整数参考封装 1797 例。在隔离的 mock/ 下测试 SDK 替身、七个运行模式、完整留出集和错误停止。只允许 release/ 五件进入设备准入，禁止传入 mock/。实卡执行前由设备负责人另行核对动态加载链、独占锁、健康、队列基线与恢复条件。工作目录必须为空。先用 audit0、audit1 各自验证零发射，然后分别用 smoke0、smoke1 检查两次发射。通过后在同一偏移和数量下分别执行 single0、single1、dual，默认八例，另可指定 --offset 和 --count。每个运行目录包含 events.jsonl、对应 PD 的 stderr，成功时另有 summary.json。

~~~sh
python3 -B "$OUT/release/fleet.py" --mode audit0
python3 -B runtime/scheduler/review.py "$OUT/release" "$SINGLE0" "$SINGLE1" "$DUAL" --source device
~~~

第二条在源树根目录离线执行。CPU 替身使用 --source cpu-mock，不计算设备效率。复核器校验逐例输出、任务分配、代次、退出、传输和时间，仍需设备侧独立核对实际任务增量及健康。主计时取首个任务发出前至全部结果校验完成的单调时钟跨度，含调度、日志和每次图生命周期，不含进程启动、初次身份检查及退出。另记启动至退出时间和各工作进程时间。两个独立单 PD 速率之和是主效率分母，另列较快单 PD 速率的两倍作分母。去掉前两个相同编号的样本后按剩余调用最早开始至最晚结束另列区间，包含各例重新分配，不代表权重驻卡性能。
