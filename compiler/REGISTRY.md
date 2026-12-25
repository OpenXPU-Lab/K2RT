# Compiler 选路和原生实现

`compiler.portfolio.Registry` 是命令、区域与框架图共用的选择入口。生产路径不导入研发搜索模块。兼容版 `compiler.v04.commands` 与 `compiler.v04.program` 转出 `compiler.ir` 的对象。原内核表中的 `cost` 只表示相对优先级。仅有设备记录、链接记录或源码时，不据此构造可计价的 `Offer`。

## 哪些调用经过 Registry

按安装命令和实际调用位置区分。安装完成不自动开启目录、自动换优或设备授权。

| 可执行入口或库调用 | Registry 的作用 | 仍由原调用者决定 |
| --- | --- | --- |
| [社区 GGML 受控执行](../runtime/reservations/README.md) | `run_ggml` 经 `bind_standard_command` 核对请求与安装。自适应热测强制按独立批准的 Catalog 核对整请求价格、实现及证据 | 冷启动与普通基线允许无价核验。现场控制器仍核验内核镜像、进程映射、数值与退场 |
| `tools/install_frontends.py --graph-tools` 安装的 `run_routes.py` | 实机同版配置由 `routes.replay → portfolio_routes._select_profile → Registry.choose` 比较单域与按行分片整图，选完才进入对应执行路径 | 主控核验现场配置。无配置时按原容量顺序，模拟端只做复验 |
| 同一安装的 `run_auto.py` | `auto_queue.open_queue` 在创建副本前按匹配负载的双顺序整批墙钟选单域或双域，方向冲突或并列保留单域 | 各域队列仍由原所有者执行。冷态和未覆盖负载不套用其他批量的时间 |
| `compiler/platform/package.py --routes` | 分行图和 `joint17/crossover17` 各自按原计量区间选择 | 该独立包没有 `run_auto.py`。单独的 `run_graph.py` 执行固定计划 |
| `compiler.ir.commands.compile_commands`、`Program`、`compile_card`、`compile_chain` | 单命令走 `registry.select_kernel`。无目录时按已安装签名、静态优先级、能力及范围筛选。紧凑布局和桥接编码器共用 `Registry.select`，有目录的编码器要求唯一匹配。三类驻留会话详见下文 | 显式布局、行列切分、归约证明、内存复用、并行通道和时序策略仍属原计划。仅尺度不可精确表示时允许自动改用 FP32 尺度 |
| `compiler.dispatch.schedule`、`kl1_dense`、`kl1_attention`、`lowbit.planning`、`platform.mixed22/mixed35` | 接口调用时按观察值和合同筛选。依赖图与搬运共用 `Registry.admissible`，多段图由 `Registry.choose` 组合 | 依赖图的波次、并发引擎、搬运和资源冲突仍由现有调度器处理。区域接口不自动接管整模型 |
| `kl1_operators.nominate`、`kl1_export.nominate_export` | 通用、视觉、语言模型算子按真实清单、ABI、局部形状和版本筛选。导出图按原计划展开局部调用 | 未获同域实测的条目仅提名。实际 Tensor、视觉和模型执行器不会自动按清单逐核切换 |
| `runtime.reservations.reserve.run_model` | 主控选用此函数时，`bind_command` 通过 `nominate` 和 `Registry.select` 核对 Stack 包及原计划，再生成参数。随后原 Ledger 独占预留整进程额度并检查空闲页 | 主控负责真实进程、加载映射和输出检查。缺退场证明保留占用。直接调用 `Invocation.command`、`k2rt-model`、`k2rt-ggml` 或 C ABI 不会触发这套核验 |

正式 `tools/kl1/build.py` 双建 Rust，调用 `runtime/dense_q4/build.sh --stack` 和 `frameworks/ggml/model/build.sh --runtime-pins`，验证链接、CLI 和 ABI，再导出整包。宽度和可选 QKV 队列在构建时指定。包内三件程序及两份清单不包含 Python 控制器。普通 GGML、Torch PrivateUse1、IREE、原生 Dense 的 PT/W8/V7、Flash 切片和共享池历史均保留各自执行路径。静态提名不能证实一次实际内核命中。

模型元数据由 `compiler.gguf` 和 GGML 前端读取。驻留 Torch 运行和验收脚本由 `frameworks/torch` 装配，旧安装路径保留转发。搜索兼容入口仍显式导入 `search`。`v04.waves/policy9/precision_policy` 等独立策略保留旧调用范围。`v01.fixed` 从`compiler/v01/fixed_owner.c` 构建 CPU 所有者，subgraphs 示例反向包含同一原件。`resident_reopen.py` 使用 `runtime.native` 的 ABI 类型。`v03.compile_model` 和 `iree_fleet` 仍分别读取 model_v02 和 bonsai 示例。算子清单中的旧路径还承担证据定位与来源说明。隔离测试只覆盖列明的入口，不代表旧目录可整体删除。

## 无价格提名

要求安装 `runtime.kl1.operators` 及其配套证据。下面是可在仓库根目录离线执行的单分片请求。示例的预算、输入身份及硬件名仅用于演示。

```python
from compiler.kl1_operators import nominate
from compiler.portfolio import Limits, Op, View, digest

op = Op("linear", (128, 4096, 256), "f32", digest("offline-tensor-linear"))
limits = Limits("offline", frozenset({"pd0"}), frozenset({"xdnn-f32-linear"}), (64<<20, 0))
view = View("f32", "pd0")
candidate = nominate(op, limits, source=view, target=view, profile="host-check")
assert candidate["impl_id"] == "kl1.tensor.linear"
assert candidate["price_ns"] is None and candidate["deploy"] is False
```

| 请求 | 校验范围 |
| --- | --- |
| 显式 `Op`、输入和输出 `View` | 依照运行时清单的轴顺序、物理尺寸、数据类型与合同。分片按实际局部行数传入。 |
| `kl1_dense.Projection` | 受管设备输入，核对 M、K、N、算术及容量下限。历史宿主输入的 V7 单独提名。 |
| `kl1_attention.Flash` | 复用原 `plan_native` 校验步幅、切片、版次及空间下限。 |
| `kl1_stack62.RunPlan` | 核对 Dense 产物、KV 版次、每层 FFN 宽度及私有区和 scratch 下限。计划摘要绑定返回行、位置和实际层序。 |

后三种请求使用原 PD0 视图。禁止用普通 `Op` 代替原生请求。清单的几何预筛不验证实际发射、权重内容、根租约、物理占用或图级质量。没有可比较价格时，同一请求出现多项匹配会报错。可提供显式 `impl_id` 或由控制端独立核对的 `installed={名称: SHA256}`，传入后逐件对照主件与依赖。默认选择运行时的当前清单，旧版只能显式指定 `revision` 回放。选中记录的 `installed_match` 仅表示与所传摘要吻合。

### 逻辑卡双域执行

已有逻辑卡控制器可在预约前通过 `nominate(...)` 绑定 `kl1.logical.card` 的单次
`split_n` 调用。传入实际绝对 `argv`、独立核准的完整 `approval` 和
`approved_sha256`。请求为既有线性运算，形状顺序为 `(M,K,N)`，原程序的
CLI 顺序为 `M N K`。批准文件锁定 `k2rt_card_get_api/run`、双域顺序、
完整命令、六件组件与独立执行证据。控制器须将当前启动器、环境、输入和
预期执行边界放进请求的语义摘要；及早核实实装原字节，并以所返回命令为
启动和退场核对依据。原资源预约、握手、规划、结果和退场检查继续生效。
内部规划器的代价是估算，票据不携带价格或部署资格。

## 有实测且已独立批准的选择

1. 由原有测量与质量校验器验证完整、同域的计时和数值回执，产生包含实际产物、证据、形状和峰值的 `Offer`。整图回执不能拆给内部算子。链接摘要不能代替独立测量。
2. 使用 `kl1_operators.describe_provider(request, offer, limits, profile=..., installed=..., evidence_level=...)`。原生提供者的 `limits.capabilities` 应含实际产物和依赖摘要。调用者负责核实来源及实装，编译器不访问设备。
3. 向独立控制端交付 `compiler.registry.manifest(providers, limits, profile)`。控制端审核后，传入受信摘要创建 `Catalog(providers, limits, profile, approved)`。自算摘要只适用于测试，不能授权部署。每个物理调用限一个批准默认，目录不能跨精度档、预算、目标或请求次数复用。
4. 向原 `Registry.choose`、`dispatch.schedule`、`compile_projection`、`place_resident`、`compile_flash` 或 `platform.resident20.choose` 传入 `catalog=`。命令图和紧凑算子链可向 `Program`、`compile_chain`、`compile_card` 传入带类型化内核的目录。最终归约顺序、缩放布局和可用实现须在核验前确定。
5. 记录 `Plan.record()`、`Schedule.providers` 或命令计划的 `decisions`。它们描述编译选择。实际提交、完成、提交后的状态更新和交付由原运行时核验。任何失败都不得触发自动重发。

原 `catalog=None` 调用兼容既有准入流程。它不会自动批准新清单项。研发侧的 `search.groups.choose` 即便传入目录也会重新检查当轮时钟、实际返回、独立质量和双顺序结果。历史实验回放留在测试侧。

社区 GGML 的整请求价格同时锁定经过测量的镜像与八个库的名称和摘要。
`Offer.requires` 必须等于
`frozenset(dependencies.values()) | {program, "pd0", image, digest([image, dependencies])}`，
其中 `dependencies` 为已独立复核的完整库名到摘要映射。交换库名会改变承诺，即使
摘要值集合不变。历史价格目录仍可用于只读复验。正式自适应热测须按原测量证据重建
目录，由独立控制端核准新摘要，并重新批准包含该目录承诺的执行字典。

### 带目录的驻留会话

控制端先确定实际使用的域，按运行时接收的顺序，把这些域的完整 `pd/ordinal/generation/pci/model` 授权记录传给 `compiler.registry.command_profile(native_sha256, grants, kind, memory, mode)`。第一个摘要对应宿主原生提供库。返回值作本次目录的 `profile`，原测量的硬件、能力和精度仍须独立匹配。域、租约代次、提供库、内存策略或下表中的模式发生变化时，原核准失效。

| 构造入口 | kind | mode | 设备镜像来源 |
| --- | --- | --- | --- |
| `runtime.packed.PackedSession` 和 `from_codes` | `packed` | `repeats` | 最终尺度、布局及归约确定的投影镜像 |
| `runtime.dataflow.ChainSession` | `chain` | `execution` | 投影、编码和行恢复各自的镜像 |
| `runtime.program.ProgramSession` | `program` | `policy` | 各图的 CL 或 SDNN 镜像，双路按重定位后的所有者逐条核对 |

控制端按上文核准目录，向会话传入 `catalog=`。独立图在 `Program` 和 `ProgramSession` 两处传同一目录。每个有类型的 Provider 的 `artifact_digest` 对应最终载入的设备镜像原字节。构造及打开前检查目录作用域、命令次序、实际视图、镜像摘要和每项选择回执。不能拿已带回执的命令图省略目录，也不能把无回执的编译结果改挂到新目录上。失败在打开原生所有者前返回。实际卡和环境身份、授权有效性、整图资源、执行与交付仍由控制端和原运行时负责。

## 多实现比较与切换

研究端把同一个物理调用的所有已计时实现传给 `search.promotion.comparison(providers, limits, profile)`。由独立控制端核对采样端点、分母、质量、设备、运行环境、候选完整性和每份证据原件。未核的示例、仅有形状或只有历史命中次数的记录不能进入比较。组中任一项越界、重复、同名或来源漂移都会拒绝整组。

获得比较组摘要后调用 `search.promotion.propose(providers, limits, profile, reviewed=...)`，由原 Registry 按设置成本加请求次数乘以耗时样本的上中位数计分。输出为选中的 Provider 和含决策记录的待审清单。这里不会调用外部执行函数。比较组摘要不能作为默认清单批准。控制端另审默认清单，保留前版与适用范围，生产入口只读批准后的 Catalog。改变请求数或预算要重审。回滚同样须重新核对适用范围、当前安装与原批准摘要，不能在一次已提交的执行中途换路。

驻留面板的联合预算仍由 `kl1_resident` 按实际不同权重和共享缓冲构造，完整布局经 Registry 选出。W20 图沿用原优先级与双域预算，组件节省量只用于同类候选排序。两者均不代替整图计时。

## 统一模型入口

### 现行包

需要产生实参时用 `bind_command`。受控调用方提供实际计划进程的参数元组（按前端约定的程序名）、CLI 文件摘要以及原始计划行。该入口先调用本文的 `nominate`，再核已批准包中的 `hook` 验收头摘要，随后从同一 Invocation 生成执行命令。验收头要求覆盖普通短版、长版、队列和诊断包。缺验收头的包仍可按原规则静态提名，执行绑定会在 Ledger 预留前拒绝。宽批必须提供 C++ 逐字段输出的原始顺序，不得重新排序 JSON。结果中 `binding_sha256` 指向原选择和核准，`command_sha256` 额外绑定两次调用、原计划和环境增量。该函数不启动进程。

```python
from compiler.kl1_model_routes import bind_command

ticket, argv, additions = bind_command(
    q, limits, profile=profile, installed=installed, approval=grant,
    bundle=bundle_bytes, build=build_bytes, inspection=recorded_argv,
    inspected_cli=recorded_cli_digest, observed=plan_line,
    scores=scores_path, hidden=hidden_path, bdf=bdf)
```

生成场景另传 `steps`。回流还需 `fixed` 三个端点。调用方仍须在同一安装中解析实际可执行文件，并复验运行进程的加载映射、设备、实际输入和输出。独立调用前端的 `Invocation.command` 只组装参数，不会自动核验包。直接调用原二进制或 C ABI 也不会经过此入口。

调用者从受控装配记录取得独立核准的整包摘要和 CLI 能力。不得用待测清单的自报值充当批准。以下示例仅授予短版的 256 审计命令及已验证的末波输出协议。输入为 `prepare` 返回的请求、原始计划行和两份未经重编码的文件。实际安装摘要须由控制器独立读取。

```python
from compiler.kl1_model_routes import PackageApproval, nominate

grant = PackageApproval(approved_digest, frozenset({"--audit"}), full_last=True)
ticket = nominate(q, limits, profile=profile, observed=plan_line,
                  bundle=bundle_bytes, build=build_bytes,
                  installed=installed, approval=grant)
```

现行包不传 revision。整包摘要同时锁定 CLI、构建、依赖、钩子和工具链。构建原件经运行时 `stack_inventory` 核验，旧构建和新包不得混配。短版可分别批准 `--audit`、`--audit512`、`--decode`、`--feedback`、`--full` 和 `--wide`。长版只接受 `--wide`。生成与回流只有前填可预知，后续步数依赖真实返回。队列仅在受控冷进程中使用前三种命令，必须显式传入两个零掩码，不接分离头行协议。Compiler 只做计划核验与静态提名。实际执行前仍由原控制器核对进程、库映射、输入和调用，验收后方可进入后续资格与定价流程。

### 独立语料块

专用短版要求构建器验证受控头文件及实际 CLI 的 `--capabilities` 响应，包内仅声明 `["corpus512"]`。取得独立批准的该包摘要后，沿用上面的 `bind_command` 和原 `runtime.reservations.reserve.run_model`。普通短版、长版、归档和队列包均不适用。单块原协议继续走各自的 `--full` 或 `--wide`。

```python
grant = PackageApproval(approved_digest, frozenset({"--corpus"}),
                        capabilities=frozenset({"corpus512"}))
```

前端 `stack-corpus` 以整件输入摘要和 1 至 12 个完整块生成一次 `corpus --plan-corpus`。原始行只去末尾 LF，保持字段顺序。每块 512 行、全行返回，四波的块内起点为 0、128、256、384。块间按原协议截回零，最后一块留 512 行。该请求使用一个冷启动所有者和一份显存预留，输出按所有块累计。命令绑定模型、整件输入、两个独立输出和 `CORPUS_PLAN`。实际文件去别名、空间、退场、各块截回及整件输出验收由控制器和回执核验器负责。未核回执不得据此计分或定价。

控制器沿用原源码成员清单，更新前端或编译器后需重新核准完整索引。语料准备、回执复核与评分在控制器之外执行。

### 长版整段前填

新长版的构建器先核可执行文件摘要并查询 `--capabilities`，只把已确认的 `["wide1024","wide768"]` 写入整包。例中仅批准 768。控制端须从独立审核记录取得含能力声明的整包 SHA。

```python
grant = PackageApproval(approved_digest, frozenset({"--wide"}),
                        capabilities=frozenset({"wide768"}))
```

768 或 1024 要求 `stack-long`、`prefix=capacity`、`batch=512`、宽度 128 或 129、完整逐行交付和独占冷启动。仍须核验原计划、原始 CLI 参数、每波真实行数、最终安装和外部预算。512 及以前的命令不自动获得更大容量，旧长版包、短版、队列和历史回放均不适用。扩展口径不继承旧评分与价格。

### 归档兼容

未传 build 和 approval 时结果标记为 `historical=True`。以下具名修订只适用于归档复验。新增构建不增加具名分支。

调用 `frameworks/ggml/model/frontend.py` 的 `prepare` 获得 Invocation。控制端核验计划进程、正式模型文件和运行包。将原计划行去末尾 LF 传给 `compiler.kl1_model_routes.nominate(invocation, limits, profile=..., observed=..., bundle=..., installed=...)`。此处 `bundle` 是原 `bundle.json` 字节。外部核实的 `installed` 应包含 `bundle.json`、`build.json`、`k2rt-model`、七个动态库及 `image_manifest` 的 SHA256。使用该模块的 `CONTRACT`，`limits` 指明 PD0 与可用预算。调用端还要核实实际运行进程加载件、环境、历史和所有相关内存池。程序计划与真执行分别校验。

该调用复用前端的 `Invocation.verify_plan`、运行时 `require_stack` 和当前普通清单。普通版按实装 build.json 与 guarded 或 guarded-release 的各自原件逐一匹配。两版 Dense 字节相同，构建来源仍分开。按实际行宽、截回重放、CPU 头和返回行绑定整次请求，给出无价候选。清单中的 Stack 实现仍然只覆盖子图。生成时 `prefill_only` 表示只有前填确定，后续取决于 EOG 与实际回执。预算下限检查只核计划 arena。受控执行仍由原调用者通过 `Invocation.command` 负责，质量与计时须另行验证。

模型提名和命令绑定要求空的 `masks` 参数。

`stack-audit` 的选择值 0、1、2 保持每个 append 的设备交付行和头消费行相等。截断操作不占行。`full-last`（选择值 3）只接受显式 `revision="model-terminal"` 的短版，核对整份包、实际模型 CLI 及运行库清单，不传 masks。前填末波交付全部行，头只消费最后一行。前一波或前几波不交付，后续单行仍逐次返回。P17 的首项为 (17,1)。原两版均拒绝该选择，即使只有一行。长版同名修订仅走原 wide。提名票据的 `widths` 按 `Invocation.calls` 逐项核验。真执行后仍要核对原计划、物理交付、实际头消费、隐藏态和词表。

## resident 图的本地算子

完整源码安装可用 `compiler.kl1_export.nominate_export(key, program, profile=path, sha256=pin, objective="batch")`。沿用 run_routes 的 key、原 plan.json 字节和已审核配置，缺省不传 profile 和 sha256 时使用原冷启动容量规则。复用前端形状推导、分配和原有图选择，列出每个物理域的局部矩阵行数、已分配槽位和实际 Tensor 选择符。单域与按行双域布局分别核容量。列出的算子不获得整图计时、已装证明或提交资格。

对已脱敏的历史 FW17 整件使用 `search.export.replay(archive_bytes, program_bytes)`。原图、双顺序、数值与完成校验仍由原核验器负责。归档缺少现场平台身份，不会填入当前键。测试按原 Qwen 参数序和计算重建 plan.json 与 model.mlir，逐件通过原始摘要检查，三个历史工作量均复现 PD0 布局。该结果不能用于当前版本选优。

## 图像序列的证据范围

`search.vision.replay(raw)` 读取运行时清单登记的视觉原件。原汇总器核对整组标签、计时边界、每个输出与交错顺序，Registry 按同一 PD 上每组 64 张图的完整墙钟时间比较串行和重叠预处理。覆盖范围从 JPEG 到排序输出。公开数据缺少当前平台键，采样显存也不能代替完整峰值，故只返回档案内次序。普通视觉算子仍由 `kl1_operators.nominate` 处理。原 `examples/vision13/report.py` 继续可用，汇总逻辑由同一树内的 `search/vision.py` 提供。

## 离线检查

### 共享源码边界

在源码根运行 `python -IB tests/conformance/model_isolation04.py`。旧符号规则的逐项结果保存在 `import_review`，按原扫描范围汇总到 `legacy_import_counts`。每项的 `source` 表示已找到源码并继续检查。实际引用图在 `python_sources`。检查包括函数内导入、仓内包初始化、宿主脚本同目录引用，无法定位、重定向、导入测试替身及生产反向引用均拒绝。函数内可选 NumPy 和测试端框架接口分列。只核 Python 文件依赖，符号是否导出、运行时加载映射与代码行为仍须实测。

当前源码运行 `python -IB tests/conformance/model_isolation04.py --tier9-source`。CI 按此选项核验现行 `archived_owner.c` 与 `.h` 的完整字节，再验证未定义 `K2RT_ENABLE_TIER9` 时保留的源码逐字匹配原 v03 与 v04 发布包的两份摘要。其余八份原签及九条既有依赖边保持不变。若同时指定 `--baseline-source`，还要求两树中的十件物理文件逐字一致。该选项仅选择被审源码。实际编译时应保证调用方和被调用方同时定义或同时省略该宏，定义为 0 也会启用条件分支。

不带选项的原命令专用于冻结版本。对现行分支执行会报告两处差异并返回 1。静态检查失败时不自动运行待审代码。在受信工作树另用 `python -IB tests/conformance/test_model_isolation04.py` 复查变异、抽象命令生成、同名镜像冲突与重试。模拟注册使用正式 Native 初始化和替身动态库。

### 编译器与回放

在含同版 Runtime 清单和保留回放数据的合并树执行。

```sh
python -IB compiler/check_isolation.py
python -B -m unittest compiler.test_kl1_operators search.test_kl1_history
python -B -m unittest compiler.test_kl1_model_routes compiler.test_model_package compiler.platform.test_graph_fixture compiler.test_kl1_export
python -B -m unittest compiler.test_registry compiler.test_dispatch compiler.test_kl1_dense
python -B -m unittest search.test_primitives search.test_approval compiler.platform.test_resident20
python -B -m unittest compiler.platform.test_portfolio_routes
python -B compiler/platform/replay_fw17.py --self-test
```

普通和带详细来源的框架入口共用同一回放与选择函数，不在运行时替换全局函数。显式提供的空回放会拒绝，缺省冷启动仍按原预算规则。现行 SDK 配置键覆盖共享夹具、图导出和选路源码。旧版本现场校准不能绑定到新版本，需要同版重新采集。公开的框架历史回放显式使用归档身份。实际 SDK 仍要求平台键。所有宿主测试都不会生成设备授权、现场定价或新的部署默认。
