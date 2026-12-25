# 跨进程 HBM 预留

## 社区 GGML

受控的 `plain` 冷启动与六步教师重放共用 `run_ggml`。先由控制端给出独立批准的 `command_sha256`、对应的 `binding` 和现场核过的 `installed`。后者包含控制器、包、重放程序包、父件、镜像、可执行文件、八个动态库及模型与输入的摘要。不能用待验的参数自行生成批准值。

`compiler.kl1_model_routes.bind_standard_command` 通过原 Registry 比对安装身份和前端生成的命令。运行时再次核对实参、环境、卡号和额度，取已验快照，在同一账本中按整个进程的上限独占预约。启动、实际映射、采样、数值验收、同步和安全退场由现场控制器负责。退场证明不全时保留预约。原始命令行只做参数装配，无法提供这些保证。

从仓库根运行 `PYTHONPATH="$PWD" python3 -BS runtime/reservations/test_reservations.py Tests.test_ggml_reserves_full_cap_and_requires_retirement` 可复核审批、额度和退场拒绝情形。

### 带目录的整请求预约

有外部批准的 `compiler.registry.Catalog` 时，控制器向原绑定字典增加一个字段，并使用独立批准的完整字典 SHA-256。字段值为 `{"provider": catalog.binding(approved_offer), "price_ns": approved_offer.ns}`。`provider` 包含 `Catalog.binding` 返回的完整记录，包括目录摘要。`price_ns` 是包含 KV 清理的整请求纳秒价格。

控制器向原 `bind_standard_command` 和 `run_ggml` 传入同一个 `catalog=catalog`，并沿用实测安装身份、原命令、原环境和现场放行流程。目录限定单个热请求、PD0 和相同的全进程字节额度。编译器按正式前端已核的模型、输入、容量、批宽、波宽和目标重新绑定完整模型区域，再核已选变体、程序、八库、证据及价格。任一不符时，入口在预约前拒绝。

账本的 `command.catalog` 保存原目录承诺。`command_sha256` 同时绑定该承诺和原命令。自适应热测（`variant=adaptive`、`mode=time`）必须提供匹配的目录。即使单独批准了无目录的命令，入口也会在预约前拒绝。冷启动核验及普通路径的基线计时仍可省略 `catalog` 参数和字段。历史无目录自适应计时记录仅供回读。

从仓库根运行 `PYTHONPATH="$PWD" python3 -BS runtime/reservations/test_reservations.py Tests.test_ggml_catalog_is_bound_before_reservation_and_to_retirement` 可复核目录混配、降级、额度和退场证明。

## 原生整栈

持有现场物理锁的控制器调用 `runtime.reservations.reserve.run_model`。入口先用 `compiler.kl1_model_routes.bind_command` 复核本次检查进程、原始计划文本、当前包、输入和命令，然后沿用双域池的同一 SQLite 文件和事务。保留原有的核卡、审批、单进程、映射、禁用集、超限熔断及退场检查。

没有验收头的包可用于计划与能力检查。受控执行要求获批包的 `bundle.json` 带验收头摘要，涵盖普通短版、长版、队列与诊断包。缺少摘要时，入口在预约和调用现场回调前拒绝。

* `page_bytes` 取该设备的页粒度。`limit_pages` 为已审核的单进程 HBM 上限，须覆盖按页进位的 Rust 池及池外尺度、临时、镜像与 SDK。池外预算须非零。片内工作区单列。采样峰值只能作观测参考。
* 当前模型只在 PD0 发射。整卡独占时在同一事务中预留剩余额度，防止旧的双域任务穿透。账本的 `charges` 因此可能含 PD1，实际 PD 和页上限在 `command` 中。控制器在锁内用 `inspect_free()` 取得 PD0 新鲜空闲页数，须至少覆盖进程上限和 `margin_pages`。
* `run_checked(command, argv, env)` 为控制器已有的受控进程调用，`env` 仅含模型端的环境增量。只有通过身份复核、监控、输出验证、关闭及空闲复核后，回传同一 `request`、`command_sha256`、整型 `rc=0`、布尔 `closed=true` 和 `idle=true`、独立回执的 `receipt_sha256`。原始回执留在受控端。
* Stack 的 `command` 和账本保留编译票的 `binding_sha256`、`bundle_digest`、`policy` 和 `cold_owner_required`。账本使用原始元数据，控制器收到的是副本。普通、长版和语料回调保持上述退场字段，控制器按票处理其冷启动要求。
* Stack 预约只接受空的 `policy` 和 `masks`，在占用 HBM 额度前核对。
* 同一个请求号仅用一次。调用进程前的空闲页拒绝可解除本次预留。进入进程调用后，异常和缺证均保留占用，禁止重发。只有提供相同账本且走该入口的程序参与协作，旧 CLI 单独执行仍须由现场独占控制器管理。

## 双域池程序

`reserve.py run` 在原有双域池程序启动前，先用同一台主机上的持久 SQLite 账本登记 PD0 和 PD1 各 4 MiB。首次启动前已计入完整的 8 MiB 底池。池中的 1 MiB 常驻权重和临时块不重复计费。原 `pool/pair.py` 和两个原生二进制均保持原样。新入口限制采用该入口、共享同一文件的启动器。原入口、任意 SDK 进程以及其它命名空间内独立的数据库不会自动参加。

## 无设备复验

从源码根目录运行，使用 Python 3.11 以上标准库及 SQLite。本地测试只在临时目录写入新账本。完整复验需自行提供原始双域配对记录，并将 `K2RT_SDK_ROOT` 设为记录内的 SDK 根路径。

```sh
K2RT_TEST_ARCHIVE="$PAIR_RECORD" python -B -S -m unittest discover -s runtime/reservations -v
python -B -S runtime/reservations/reserve.py verify "$PAIR_RECORD"
```

第一条执行独立主机进程测试，包含配对记录回放。第二条校验双域工作进程记录。每轮测试的 PID、竞争胜者和时间会变化。

- 在 Windows 上运行的 报告 和 测试日志 记录本轮 13 项测试。8 个独立进程竞争 16 MiB 整卡额度和各 8 MiB 域额度，2 组成功，6 组被拒。三启动器另抢一组，获准者在首次创建工作进程前已持有 8 MiB，另两者被拒。两名工作进程是宿主协议替身，利用历史记录经实际管道返回本进程 PID，未调用 SDK。
- 故障覆盖单域不足、整卡不足、三域原子记账、两卡隔离、重复请求、启动器硬退出、首次创建前与尝试创建后的错误、工作进程退出、空成功输出、错误 PID、等待失败、释放失败、缺失销毁及加载记录异常。
- 历史真机窗口 `pool-01` 只证明已有双域工作进程的传输与释放记录。本项宿主测试不提供新的设备计时、吞吐或驱动级配额结论。

## 独占窗口内的受控竞争验证

在相应的真机验证中，两名启动器共用案例目录的临时数据库。首位预留 8 MiB，另一位在创建任何设备工作进程之前被拒。首位在 PD0、PD1 各完成 33 轮数据核对，两笔 SDK 分配均经释放、流销毁和所有者核验，最终账本占用为零。

`entry.sh` 仅供外层窗口负责人在独立案例目录使用。它用 Python 3.10 兼容的标准库入口 `window.py` 和原 `../pool/k2rt-pool`，只在该目录的 `reservations/` 子树内创建记录与共享账本。它不读取或修改生产账本，不能用于多个独立窗口间的配额管理。外层必须已经独占设备。

首个启动器预留两域后，在首次创建工作进程前，启动第二个独立 Python 进程，走相同的预留入口。第二个启动器必须因整卡额度不足退出工作流程，且尝试启动工作进程的次数为零。首个启动器复核拒绝记录后才放行两个原生工作进程。原始证据包括 `gate.json`、`denied.json`、`final.json`、`ledger.sqlite3` 和唯一 `run-*/` 子树。复制整个案例目录后可在 Windows 上执行以下命令。

```sh
python -B -S runtime/reservations/window.py --verify "$CASE_DIR"
```

命令以只读方式核对 SQLite 完整性、唯一请求及其终态、两个启动器的身份、拒绝时持有量、实际工作进程 PID、双域 XRE 记录和最终零占用。输出应与该案例 `stdout.log` 的 JSON 对象一致。外层独立核查启动器 PID 对应 `run.json`，以及二进制、动态加载链、设备前后状态和各队列计数。协议替身也可产生相同结构的回执，单凭此命令的成功状态无法判定设备来源。

## 设备入口与部署边界

仅供统一设备窗口负责人集成。仍需在外层申请并持有原有共享锁，按当次实际机器身份、空闲 HBM、服务、健康、完整依赖链和恢复条件核准运行。以下演示只允许同时容纳一组原双域负载的宿主预算。该数值不来自空闲容量查询。外层应为驱动开销和其它保留量留出余量。

Linux 上由同一受信任服务账户使用持久本地目录 `/var/lib/k2rt/0000:01:00.0/`，该目录预先创建并限该账户访问。所有参与者必须使用相同挂载、相同账本和一致的 SQLite 文件锁语义。首次部署只初始化一次。不要为新任务重建、克隆或轮换账本。传入经过窗口核验、同目录包含 `libk2rt.so` 的 `k2rt-pool` 绝对路径。运行目录自动创建。示例中的 `POOL_WORKER` 与 `REQUEST_ID` 由负责人指定。

```sh
python3 -B -S runtime/reservations/reserve.py init --card 8388608 --pd0 4194304 --pd1 4194304
python3 -B -S runtime/reservations/reserve.py status
python3 -B -S runtime/reservations/reserve.py run "$REQUEST_ID" "$POOL_WORKER"
```

- 同卡的任意非空 PD 集合按一次 `BEGIN IMMEDIATE` 事务检查、整组写入和提交。总额和每个 PD 均独立检查。不同 PD 的空闲额度不能抵补。纯宿主 `Ledger(path, bdf=...)` 可登记其它规范小写 PCI BDF，每张物理卡对应独立文件。真机入口固定 `0000:01:00.0` 与 PD0、PD1，只接入已核的双域复制工作进程。未实现通用多域工作进程、跨机仲裁、设备级共享分配器或自动发现拓扑。
- 每次成功登记存放唯一请求号、随机 256 位凭据摘要、PID、时间和字节。请求号在账本内永久唯一，重复提交已登记请求不会启动新进程。PID 仅用于审计和附加核验。若本进程在首次尝试创建进程前捕获异常，则按原凭据登记 `never_started` 并归还。创建尝试开始即按可能已提交处理，异常、崩溃、状态不明、记录缺损均保留整组。没有按时间、PID 消失、重启、离线回执或退出码自动回收的路径。未知状态由窗口负责人隔离并独立查明，本工具不提供强制释放命令。
- 工作进程、运行库、SDK 和 `pair.py` 的 SHA-256 固定于历史窗口清单。启动时使用受控加载路径。原 `pair.run` 在随机新目录中执行两个子进程并核对进程身份、所有者、代次、流、常驻与连续空间。退出后再次独立校验原始记录，包括每域 33 轮回读、34 次等待、完整 XRE 地址范围和事件顺序、关闭消费、成功释放和销毁，核对加载日志与现场子进程 PID。仅当全部符合才按本次凭据、原额度和未完成状态原子写入完成回执。外层窗口的设备空闲与健康检查仍然独立。
- 本地 SQLite 文件和运行目录必须由受信任账户保护。进程内模块、系统依赖和受审程序目录须受控。文件摘要用于核对已有记录，无法防御有权修改账本或运行时文件的恶意进程。宿主额度不替代原生所有者、实际设备分配、碎片检查、完成票据及释放责任。
