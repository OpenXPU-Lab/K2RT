# K2RT 质量评估

从仓库根运行，Python 3.10 以上，标准库。入口 quality/check.py 不导入实验目录。包目录为 quality/k2rt_quality。控制端将 quality 放在受信任的模块路径，使用 Compiler 准入时还需仓库根。工作流、授权和设备调度归主线。

## 最小复验

```sh
python -IB quality/tests/standalone.py
python -IB quality/check.py geometry m
python -IB quality/check.py summary m quality/tests/mini-first.json 77028668d4100ae14887efb98b22275485a6697374010631993f18d7d9693105 b5016ebdf122eea0af2cd55bef690d565d0629c8dce26ccf639d1caf51d6819d
python -IB quality/check.py precision quality/tests/mini-partial.json 97f3adecbe0f135273e8a0bfaeed22012d9b9bdf91b4a862c18c18ae857e74d8
```

后两条使用已公开的不同样本，均预期退出 2。首块只覆盖 255 个目标；两片覆盖 [97,109)、[505,517) 的 6120 个目标。两片 F16 与 Q4 的 PPL 分别为 17.6825959332 和 19.9423790580，F16→Q4 平均 KL 为 0.1537805324，Top1 一致 4980 个。最大 KL 位于块 99 的 logit 341。这些结果不代表全集，不给模型或设备通过结论。

standalone.py 在独立解释器中运行本地测试，拒绝路径中含 examples 目录的文件打开请求，并核对两份原生源码摘要。它不进行编译。集成正式 GGML 模型目录后，可另外运行以下命令。参数目录会被导入执行，只能使用已审查的源码。

```sh
python -IB quality/tests/interop.py frameworks/ggml/model
```

互读测试覆盖两种几何的全 512 行、16 组宽度与提交方式和 96 个拒收案例。只用合成输入，CPU 侧复用测试向量验证读取和对齐，不提供设备精度结论。

## 标准语料与回执

|标识|原始 ID 数|完整块|计分目标|尾余|每块首字替换 BOS|
|---|---:|---:|---:|---:|---|
|m MiniCPM5|286583|559|142545|375|否|
|t TinyLlama|338294|660|168300|374|是|
|l Llama 2|335687|655|167025|327|是|

固定 WikiText-2 raw test，1290590 字节，原件与分词完整序列的 SHA256 见 k2rt_quality/contracts.py。送入原前端时只移除末尾一个 LF，禁止反转义和解析特殊词元，按原词表加入声明的特殊符，不自动追加 EOS。seq.i32 保存分块前完整小端 int32 序列，含尾余。仅在实际输入时按词表替换各块首字。每个 512 块重置 KV，独立单序列，历史标准 b/ub=512，F16 KV、FA 开、4/4 线程、无预热。logit i 预测同块 ID i+1，全局目标位置 512×chunk+i+1。零基 [256,511) 计分。所有 512 行逐字比较，前 511 个标签的诊断和 255 个标准标签分开。旧 MASK 只返回后 256 行，OLD255 只能核相交的 255 行。

```sh
python -IB quality/check.py corpus m RAW_TEST SEQ_I32
python -IB quality/check.py collect m CONTRACT_SHA RECEIPT_PINS_JSON PINS_SHA NEW_SUMMARY ROOT_A ROOT_B
python -IB quality/check.py summary m SUMMARY SUMMARY_SHA CONTRACT_SHA
python -IB quality/check.py precision MINI_WITNESS WITNESS_SHA
```

corpus 复核两个完整文件的字节身份，不执行分词。collect 读取原 wiki57-independent-pair-v1 合同、独立分片收据、日志和 positions.tsv，使用外部指定的 SHA，独占新建输出文件。首片一块，其余每片最多 12 块。禁止重叠、重复、越界、截断、非有限值及位置错配。summary 重算紧凑统计，不宣称读取了原词表。same-gguf 对照要求同一模型和 CPU 参考；cpu-precision 仅接同 CPU 栈的 Mini F16/Q4，按实际参考方向报 KL。仅汇总已知目标的 NLL 和分母，整套 PPL 等于总 NLL 除以总目标数后取指数。失败和缺片留在结果中，缺片不给全量指标。1 表示证据无效，2 表示覆盖不全或指定的等价性检查失败。0 也不授予发布或价格。

precision 接收原 main64-mini-wiki-witness-v1 的合并见证。固定 mini-reference.json 只含已公开的 48 个历史 Q4 分片 NLL、20 个诊断坐标、共用参考的排除清单和来源摘要。校验分片位置与摘要、块级误差界、Top1、KL 最近秩、历史 Q4 NLL 和诊断行。shared_reference_targets 依赖原回执对 FP32 字节匹配的声明。不能由相同 NLL 证明向量相同，不能相加两段 KL，也不能由两次 Top1 改变推出首尾 ID 是否相同。

### 设备与 CPU 三臂汇总

```sh
python -IB quality/check.py triad --pair m M_SUMMARY M_SHA M_CHART M_CHART_SHA --pair t T_SUMMARY T_SHA T_CHART T_CHART_SHA
python -IB quality/check.py cpu l SHARD_0 SHARD_1 SHARD_13
python -IB quality/check.py cpu t TINY_CONTROL --tiny-witness
```

triad 接受每个模型一对外封文件 wiki57-live-summary-v1 和 wiki57-position-chart-v1。Llama 2 全量封板后追加 --pair l L_SUMMARY L_SHA L_CHART L_CHART_SHA。每对必须覆盖全模型。只要所给各对通过，命令退出 0，未给出的模型列入 missing_models。只有三对都齐才有 all_models_complete=true。保留 CPU、修复社区 stock、原生 native 与采集方法。核对 56b 或 56d 路由、投影和装载覆盖、逐块误差、四类 Top1、全局极值及目标坐标。Mini 另核 48 片历史 CPU 与修复社区对照。复用历史分数和重新配对分开统计。

封存位置图给出所有计分块的统计及每臂每类最大的 8 个位置。它不含逐位置原表。全词表相同仅指原件中 stock 与 native 的字节身份声明，不能由统计量相同推出。CPU 对设备 KL 方向固定。全局和若由均值乘回分母，字段标注 implied_by_closed_mean。控制端须独立确认文件来源和封板。

cpu 对每片读取 receipt.json、positions.tsv、out.log 和 err.log，限制为固定加载器与四线程签名，检查全位置自比较、打印 PPL 和连续覆盖。只接受从块 0 开始的原始连续分片。缺片时返回 2 且 full_ppl 为空。Tiny 的 1+1 见证只能单独复验，返回 2，不得补入从 1 起的 12 块分片。CPU 本机连续覆盖和现场设备进度各自独立，不能拼接。

Llama 2 的两份全量签件和外层进程汇总均闭合后，可独立校验三件的共同范围。

```sh
python -IB quality/check.py triad --pair l triad57resultl.json "$SUMMARY" positions57l.json "$CHART" --llama-outer outer58l.json "$OUTER"
```

Llama 2 固定 335687 个输入位置，655 个完整块、167025 个目标、327 个未评分尾部位置。三个角色均为新采集，每角色 56 个窗口，共 168 份执行回执。原生 56b 应有 146720 次逻辑投影。外层检查模型、协议、清单、覆盖、进程数、发射和峰值一致性，不能替代逐进程回执核验。部分结果没有全量资格。三件的摘要都应来自独立签发方。

### MiniCPM5-2B 全量 CPU 对照

[公开摘要](k2rt_quality/mini-cpu.json) 仅含 WikiText-2 raw test 的 CPU F16 → CPU Q4_0 配对。固定普通 f68 前端、单序列、F16 KV、Flash Attention 开、上下文及批宽 512、推理和批处理均为 4 线程，无预热。两个模型使用同一输入序列，不替换首词。结果衡量该 CPU 协议下更换模型精度后的整体差异。设备实现误差、融合收益、部署资格均未由此评估。

286583 个输入位置组成 559 个完整非重叠块，余 375 个位置舍弃。每块按零基输出位置 256 至 510 预测下一词，共 559 × 255 = 142545 个目标。按目标计数汇总，不能对分片 PPL 求平均。

|指标|全量结果|计算口径|
|---|---:|---|
|F16 PPL|14.6246370843|exp(382406.5517151895 / 142545)|
|Q4 PPL|16.5855889181|exp(400342.50480941264 / 142545)|
|平均 NLL 增量|0.1258266028|Q4 减 F16，单位为 nat|
|平均 KL|0.1576559694|KL(F16 ‖ Q4) 总和 22473.07015593706 除以 142545|
|Top1 一致率|80.45389175%|114683 / 142545，比较两模型首选项，不代表命中真标签|
|logit RMSE|0.8420997524|平方误差和除以 142545 × 130560 个词表元素后开方|

最大 KL 为 9.1393901234，位于第 471 块输出位置 371，两模型首选项不同。最大绝对 NLL 差为 12.6366493864，位于第 214 块输出位置 322，首选项相同。极值坐标均为零基。

```sh
python -IB quality/check.py mini-summary
python -IB quality/check.py mini-summary --private FULL_WITNESS HISTORY
```

第一条命令仅使用公开摘要。逐片按起点、块数、Q4 FP32 整表 SHA256 和 Q4 NLL 总和重建原历史索引，所得 SHA256 必须与先前独立固定的 d7fb9b58… 相同。48 片全部吻合。历史同分指这些分数流的承诺及损失完全一致，未重新读取原始分数表。摘要还可独立重算全局加权指标，极值位置依赖外封。第二条命令从完整封件与历史原索引重做投影，包含块级极值核对。完整封件 SHA256 为 5f73cd9b…，由下述 mini 命令复核每片三件后重建。第 505 块起的旧片沿用已封 run 与 pair 双摘要，未补造 CPU 签名。完整摘要、语料及模型身份、工具和加载器摘要见 JSON。未收录词元、原始张量或本地路径。

### Mini CPU 全量续测

#### 有限分片执行

只读聚合仍用 check.py。实际运行单列在 run_mini.py，由控制端在批准的离线 Linux CPU 窗口执行。plan 只列本次 1 至 4 个不同起点的范围与空间，不启动程序。run 无默认分片、无自动重试和续跑。

```sh
python3 -IB quality/run_mini.py plan --first 0 1 505 553
python3 -IB quality/run_mini.py run --first 0 \
  --history HISTORY --kit KIT_TGZ --capture CAPTURE_DIR/libllama-perplexity-impl.so \
  --reducer REDUCER --corpus RAW_TEST --q4 Q4_GGUF --f16 F16_GGUF \
  --sdk XRE_DIR XDNN_DIR --output NEW_BATCH --timeout 900
```

仅移植原 hpfull 的标准 Mini 分片启动与配对。控制端继续负责四逻辑 CPU 隔离、主机余量、独占调度、只读挂载、关闭网络与不暴露加速设备。须有 tar、ldd、可写私有临时空间和同一套工具、SDK、历史投影与两个模型。无需提供旧 pair、cpu 或 bridge 脚本路径。固定工具和加载器摘要、CPU 签名、普通 f68 前端及四线程参数。默认每个推理进程限时 900 秒。每片先跑 Q4，再由 F16 经 Unix 套接字按行送入原归约器，最多一片 Q4 临时表，不保存 F16 分数。满片 Q4 表 1598054400 字节，启动前至少要求输出盘空闲 33845009884 字节，包含 30 GiB 保留。

只接受全新批目录。独立复验流帧、全序列、分数摘要、打印 PPL、三件和回执后，先回收当片临时分数，再发布 shard-FIRST。保留 run.json、pair.json、positions.tsv、q4.json、两臂限长日志与 reduce.err，供旧审计和独立复算。Q4 分数若与历史不同，保留 distinct_local_q4_score 分类。批次保存 batch.json 和成功时的 complete.json。可捕获的批内故障只保留 failure.json 的阶段、首块、错误及已完成片号，已发布片不变。预检拒绝不创建批目录。强杀、断电或磁盘异常可能遗留私有暂存件，工具不扫描清理旧批次或用户输入。

移植版经过小型合成验收。切换前须在独立新目录用已封窄片复核真实工具链、两臂分数与序列摘要、逐行表、数值、退场和临时分数回收。耗时字段不要求相同。既有批次、现场执行器和其他模型均不自动切换。

#### 只读汇总

直接从每片的 run.json、pair.json、positions.tsv 生成兼容累计摘要。参数传各片目录，包含已有片与新增片，顺序不限。HISTORY 为已核定的 history.local.json。NEW_JSON 必须尚不存在。可用 --expect SHA256 在落盘前要求输出与外封件逐字相同。

```sh
python -IB quality/check.py mini HISTORY NEW_JSON SHARD_505 SHARD_0 SHARD_1
```

逐行检查全局位置、两列 FP64 NLL 序列摘要、TSV 摘要、误差界和 510/400 记录，并重算分片与整集指标。按原协议使用稳定求和，合并时按块号排序。拒绝失败标志、重复、缺行、越界、工具或加载器变化。缺片时保留部分结果，返回 2。输出保留原 v2 格式，标准输出另有摘要和重验范围。只有三件能证明的内容被复核。原始 FP32、日志、进程环境与真实装载未在这里重验。旧 505 片没有 CPU 签名字段，仅接受已核定的那一对 run.json 与 pair.json 摘要，标记 legacy_signature_inherited。外封和授权由控制端独立保管。

对原 main59-mini-f16-q4-cpu-full-v2 累积摘要，使用控制端另行保留的 history.local.json，首次可以省略 --previous。后续输入须包含全部旧片与新增片。不要将多份累计摘要直接相加。

```sh
python -IB quality/check.py precision CURRENT CURRENT_SHA --history HISTORY --previous PREVIOUS PREVIOUS_SHA
```

核定 CPU、加载器、历史投影和语料身份，按每片 score 摘要匹配历史 Q4，再独立复算块与分片的 PPL、KL、Top1、RMSE、极值及全局坐标。旧块与旧分片必须保持原值。missing_shards 按 [首块, 块数] 给出续测清单，控制端由此排程。只有 48 片、559 块和 142545 个目标均齐全，且原全量指标吻合才返回 0。完整性与 Q4 历史一致性分列。此格式没有逐位置秩计数，不给 KL 分位数。只读小型摘要，不复读张量或模型。

## 受控完整向量

### 标准 CPU 前缀与返回行

```sh
python -IB quality/check.py selection LEFT_JSON LEFT_SHA RIGHT_JSON RIGHT_SHA
python -IB quality/check.py selection LEFT_JSON LEFT_SHA RIGHT_JSON RIGHT_SHA --rows IDS LEFT_ROW RIGHT_ROW
python -IB quality/check.py selection LEFT_JSON LEFT_SHA RIGHT_JSON RIGHT_SHA --rows CORPUS_IDS LEFT_ROW RIGHT_ROW --text-ids-sha CORPUS_IDS_SHA --decimal
```

输入为 Mini 或 Tiny 的标准 CPU 控制端记录，含 model、input、receipt、summary、sha256 和 hashes。要求同输入、模型、文件身份、容量、批宽及头实现声明，逐次复算 [起点, 长度, 跳过行, 累计返回行]，按原输入位置对齐所有公共行。可比较同一请求、同 P 的 all 与 last，或同掩码下相邻 P 的前填与教师边界。禁止同时改动 P 和掩码。重跑身份和二进制、库、线程、重排路径仍由控制端独立核定。

--rows 接受两个原始小端 FP32 单行文件，位置为两次请求较大 P 减一，标签为原 ID 序列零基下标 P。默认使用完整小端 int32 请求。指定 --text-ids-sha 时校验文本词元文件并按请求长度取前缀，二进制摘要仍必须一致。输出含词表索引，只供受控端使用。单行指标按左到右计算，signed_nll 为右减左，其他行只比摘要。不提供分数时 metrics 为空。0 表示公共行摘要一致，2 表示存在不一致，1 表示证据不合法。若整表摘要不同而全部对应行摘要相同，应检查生产端是否把其他臂的行列表写进当前回执，保留失败原件。

仅输入临时文件重建时，须提供 --rows 实际核定同一份 ID 字节及长度，输出 same_input_stamp=false。模型文件身份变化仍拒收。--decimal 用独立的 48 位十进制指数加权与对数配分函数计算双向 KL 和目标 NLL 差，按原数值审查容差复核正向 KL 和目标差。该选项只对选中行生效，不改变逐字门。

在丢弃整表前，用同一个不可变 bytes 对象核对整表和每一行，勿按 all 或 last 模式从其他运行取行摘要。以下 record 是即将落盘的标准 CPU 控制端记录，data 是本次实际输出文件的完整字节。函数按原位置报告首个不匹配行，只为每行创建视图。

```python
from k2rt_quality.partition import verify_inventory
verify_inventory(record, data)
```

### 受控块与生成

```sh
python -IB quality/check.py block ROOT PLAN_SHA
python -IB quality/check.py matrix ROOT MATRIX_SHA
python -IB quality/check.py witness RESULT_JSON RESULT_SHA MATRIX_SHA m 510
python -IB quality/check.py greedy ROOT PLAN_SHA RECEIPT_SHA
python -IB quality/check.py cpu-shapes NEW_CPP
```

保留既有 block.compare.v1、block75.v1、natural.v1 和完整回执的字段。见 tests/test_block.py、test_matrix.py、test_generation.py 中的可执行夹具。所有输入身份、加载库、转换过程、实际执行、冷启动和闭窗状态须由控制端独立验真。CPU 四模式用同一程序和布局，MASK→ALL 改输出掩码，ALL→SPLIT 改提交宽度，SPLIT→CAP64 改容量。8×64 不能声称一次 PP512。128 与 129 两档单独控制，见 cpu_shapes 和 wide。真实生成分歧后停止同前缀分布比较。

只有获准构建的控制端才使用以下路径。C++17 源码在 native，cpu_block.cpp 需要绑定的原 CPU 前端和四个库。matrix.cpp 只使用标准库，在批准的 Linux 环境用新目录构建。下列命令使用可信共享库，禁止由待验数据指定可执行文件。

```sh
bash quality/build_cpu.sh NEW_DIR
python3 -IB quality/check.py fast ROOT MATRIX_SHA NEW_DIR/fast75.so SO_SHA --private
python3 -IB quality/check.py variation PRIVATE_JSON PRIVATE_SHA MATRIX_SHA m 510 SO_SHA
```

fast 保持原数据布局，流读全部返回行，六对共享分布，再以 Python 对首差、极值、固定位置复算。带 --private 的输出含词表索引，严格本地留存；默认只输出兼容汇总。variation 复核 TV、KL 界与样本覆盖，脱敏仍须外部审查。

## 准入

### FlashAttention M64 与 KV 稳定性

```sh
python -IB runtime/dense_q4/test_images.py
python -IB quality/check.py rollback
python -IB quality/tests/test_rollback.py
python -IB quality/check.py kv ROOT PLAN_SHA RECEIPT_SHA
python -IB quality/check.py invariance FILE SHA
```

M64 直接使用运行时的镜像清单门。正式 384 件必须含修复件 949a1d…，拒绝 b69784…，374 件仅作独立比较。清单测试不证明实际装载或执行。整图 8×64 的提交宽度另验。

rollback 重放历史 kv-fix 公开的扫描、污染、回滚、调用范围和三个模型对照。kv-regression.json 仅整理原公开观察及 kvresults57 对应 bridge 参照，保留固定摘要。依赖运行时的 group56/kv57/public/gate.py。原路径的 790490/790528 个输出字对污染敏感。三模型回滚合计 32 个位置，仅同时限制 K、V 的对照全部恢复。测试保留 67 个拒收样例。这些是既有实测记录的复核。新回执的返回行、物理槽和跨批宽可见前缀分别由 kv、kv.physical 和 invariance 检查。

### 真实生成和诊断

下列名称接在 `python -IB quality/check.py` 后。所有原文、ID、向量和完整输出留在获准的私有目录。SHA 来自独立回执，不能由候选自行登记。

|命令及参数|核验范围|
|---|---|
|tasks RESULT SHA ARM EOG_JSON|锁定的九个本地提示和原归一化规则。不能当作公开标准任务得分|
|choice ROOT PLAN_SHA RECEIPT_SHA|多选任务连续标签 NLL、预先声明的长度归一化、平票和回归|
|natural ROOT PLAN_SHA RECEIPT_SHA|自由生成，两臂分叉前的共同上下文|
|feedback ROOT PINS_SHA VERDICT VERDICT_SHA EXIT|自然生成、教师回放、截尾重放的实际输入和三条对照，保留原差异状态码|
|kv ROOT PLAN_SHA RECEIPT_SHA 或 adapter ROOT PIN|同一序列的回滚、污染、恢复和所有返回行|
|position ROOT PLAN_SHA|Mini 两块五个位置的 CPU、同切和设备边界|
|trace ROOT PLAN_SHA RECEIPT_SHA|F16、CPU Q4、同算序、设备、融合五臂已采集观测点|
|query ROOT PLAN_SHA RECEIPT_SHA|逐查询注意力状态及首个已观测差异|
|order FILE SHA 或 invariance FILE SHA|异步依赖和跨批宽、陈旧后缀及重复调度|

按真实采集范围解释首差。没有独立同算序参考时，CPU 与设备差异包括算序、表示和后端影响。没有观测的层不能由下游输出补证。

### 私有逐行证据

受控调用者先验原始执行身份、完整回执、同步、实际路径及退场。全表仍在时调用下列命令。输出路径必须新建在私有目录，保留输出 SHA 的独立签件。不会删除任何输入。

```sh
python -IB quality/check.py compact pins.json "$PIN" out input.i32 scores.f32 private.json --hidden hidden.f32
python -IB quality/check.py rows private.json "$SHA" out input.i32
python -IB quality/check.py rows A.json "$A" A.out A.i32 --against B.json "$B" B.out B.i32
python -IB quality/check.py rows A.json "$A" A.out A.i32 --against B.json "$B" B.out B.i32 \
  --focus 16 --scores A.scores B.scores --hidden A.hidden B.hidden
```

pins.json 需有 kind、identity、contract、input、receipt、model、scores。除 kind 外均为小写 SHA256。identity 绑定实际执行身份，contract 绑定共享评测协议，input 为原始小端 i32，model 为相同 Q4 文件，scores 为整个 FP32 流。每种 kind 必须绑定对应的 receipt。

|kind|receipt|范围|
|---|---|---|
|graph|原始 out|Mini/Tiny 短版 S256 audit 和 S512 audit512，另需 hidden 全流摘要和 plan 即 out.plan 排序紧凑 JSON 的 SHA256|
|cpu|标准 CPU 行清单 JSON|Mini/Tiny 旧 CPU all/last，不传 --hidden|
|standard|原始 GGML request、calls、rows、closed 回执|已登记 Mini/Tiny/Llama 2 的 cpu、plain、project、capture、duo，支持 all、last、P512 score，不传 --hidden|

graph 的 selection=3 另需 program 字段，外部须独立核准新版可执行文件 SHA256。拒绝已知旧程序和缺失 widths 的报告。每次 append 的 widths 依次给物理交付行和头消费行，不含 cut。前波 NONE，最后一波物理 ALL，头只消费末行。例如 P17 为 [17,1]，P401 为六个 [0,0] 和 [17,1]。教师与回放均为 [1,1]。原 0/1/2 不附 widths。建议同一新版程序、输入和执行约束分别采 ALL、LAST、full-last。ALL 与 full-last 核同上游不同头宽，full-last 与 LAST 核同头宽不同上游。仅凭输出差异不推定某个内核。

standard 的原始回执没有模型或 ID 摘要，须由可信外封绑定真实输入和执行身份。重验每次应用层调用的起点、批宽、跳过数和累计输出。单块 P512 score 返回 256 行，256 至 510 共 255 个标签。与 all 交叉仅取共同位置。非标准附加教师行不属于 WikiText 分母。调用批宽与容量分别保留。不同路径的比较仅反映端点差异，不能推定实际后端命中。

旧 CPU 大流已回收时可用下列命令。限相同模型、干净序列、P、宽度 64 和相同 ALL 或 LAST 选择。方向为 CPU 至 graph。CPU 只验选中位置的原行及其在回执中的身份，未重新读取整表。

```sh
python -IB quality/check.py rows private.json "$SHA" out input.i32 --cpu cpu.json "$CPU_SHA" --focus 16 --scores cpu-row.f32 scores.f32
```

保留小回执、原输入和 private.json。后者包含 Top1 和标签，禁止公开。按实测事件验 cut、重放、脏尾恢复及两个流。P17 LAST 返回 13 行，去重后 7 行，位置 16 至 21 共 6 个标签。脏尾不计分。位置 22 无下一词。共同位置按完整干净序列 SHA、模型和协议对齐。差异返回 2，错件返回 1。仅摘要能重验行身份、重放和损失汇总，不能重新证明原始值有限或重建 KL。--focus 可传原表或对应位置的原始单行，均按行摘要重验。只有带标签行输出 KL、TV 和 NLL。头前隐藏态已不同的行不能仅由输出头差异解释。未验证物理 KV 全槽及部署资格。

### 宽批逐位复验

封存结果见 [宽批固定前缀摘要](k2rt_quality/wide-prefix.json)，仅覆盖 MiniCPM5-2B、TinyLlama-1.1B 的指定 Q4 输入。CPU 和 Stack 均请求 ALL，容量 512，应用层批宽相同。单波 128 或 129 行分别有 127、128 个下一词标签。512 行按四波执行，宽度 128 分四个等长批次，宽度 129 分三个 129 行和末批 125 行。完整请求的诊断区间有 511 个标签，标准区间只取输出位置 256 至 510 的 255 个标签。各批宽使用同一输入，不能将两次结果合并扩大样本数。

```sh
python -IB quality/check.py wide-summary
python -IB quality/check.py wide-summary --private MANIFEST CONTROL
```

公开复核检查外封、范围、分母和跨宽一致性，从 NLL 总和重算 PPL。私有复核还需要正式模型读取器、原始小回执以及控制目录内的 wide-inspection、wide-cpu、wide-pairs。它重算每个标签的 NLL 汇总和 Top1 计数，核对真实回执、共同前缀及流摘要。KL、RMSE 和最大绝对差取自主线对原始分数流的评分，不从行摘要倒推。两种命令均不读取大表。返回 0 表示封件复核一致，不能据此声明 CPU 与设备逐字相同。该前缀未绑定官方全语料协议。

|模型|512 行标准区间 CPU → Stack PPL|平均 KL|Top1 一致|真标签命中 CPU / Stack|
|---|---:|---:|---:|---:|
|MiniCPM5-2B|96.96502 → 97.79977|0.00630628|236/255|58 / 57|
|TinyLlama-1.1B|14.94375 → 14.98096|0.00264175|236/255|93 / 98|

对每个模型，将批宽从 128 改为 129 后，512 行 CPU 分数、Stack 隐藏态和 Stack 分数三份文件各自的 SHA256 均未改变，短前缀的对应行摘要也一致。CPU 与 Stack 在八组中的每个返回位置均有分数位差。该结果不能用于证明两后端逐字等价。单波 128、129 的 Top1 一致数分别为 Mini 118/127、119/128 和 Tiny 120/127、121/128。

需要同树正式 frameworks/ggml/model/review_wide.py。直接传入其八字段 positions.json 和独立 SHA，无需改写回执或复制原始流。容量 512，模型为登记的 Mini 或 Tiny，width 为 128 或 129，prefix 等于 width 或 512。

```sh
python -IB quality/check.py compact positions.json "$PIN" out ids.i32 scores.f32 wide.json --wide --hidden hidden.f32
python -IB quality/check.py compact cpu-pins.json "$CPU_PIN" cpu.out ids.i32 cpu.f32 cpu.json
python -IB quality/check.py rows cpu.json "$CPU_SHA" cpu.out ids.i32 \
  --against wide.json "$WIDE_SHA" out ids.i32 --wide-scores cpu.f32 scores.f32
```

CPU 使用上面的 standard 格式，CPU 与 Stack 的 identity 独立。两者同一模型、序列、合同、前缀、应用层批宽，CPU batch 为 256 或 512，输出 all 或 P512 score。也可将第一臂换成同输入、同版型的另一个宽批。跨宽度仅报告端点变化。两个短前缀的长度不同，禁止强配。两份完整请求可交叉比较。

首次核对真实采样、提交、物理切片、头行、每行有限性及两表摘要。--wide-scores 重读分数，包含无标签的末行，首差为零基行号和词表列。逐字差异返回 2，材料不符返回 1。wide.standard 仅在 512 行请求中统计 [256,511) 的 255 个目标，提供 PPL、KL、Top1、NLL 等，输入为指定的一块，不证明语料来源或全集覆盖。wide.diagnostic 仅在全部行可对齐时统计 [0,prefix−1)。移除大表后可省略 --wide-scores 复验承诺和损失差，不能据此复算 KL。

### 自由生成与回收

需要同一源码树内的 frameworks/ggml/model/model_generation.py。两臂使用其 pins.json 布局，分别承诺 reference 和 candidate，模型及 natural.json、prompt.i32、end.i32 相同。执行身份由外部独立复核。

```sh
python -IB quality/check.py trajectory A "$A_PINS_SHA" B "$B_PINS_SHA" private.json
python -IB quality/check.py trajectory A "$A_PINS_SHA" B "$B_PINS_SHA" private.json --replay "$SHA"
```

首次读取所有分数、隐藏态及回执，逐步复验实际反馈、最低 ID 贪心、停止、尾部和全流摘要。输出的 SHA 另存于受控台账。回收两个大表后仍需保留两臂其余小件。重读复核原回执、steps、行承诺、共同上下文及首差。共同上下文止于首次不同的选择，包含做出该选择的行。KL 等数值依赖首次签件，不能仅靠摘要复算。命令不打印原 token 序列，不删除文件。隐藏态、词表或选择发生差异返回 2，材料无效返回 1。

### 同一会话的自然、教师和回放

已封 feedback73 走单臂入口。需要与 trajectory 相同的正式模型包。ROOT 含 out、natural.json、steps.i32、fixed_steps.i32 及四个原始 FP32 流，INPUTS 含 prompt.i32 和 end.i32。

```sh
python -IB quality/check.py feedback-rows feedback-unified.json "$PIN" m ROOT INPUTS private.json
python -IB quality/check.py feedback-rows feedback-unified.json "$PIN" m ROOT INPUTS private.json --replay "$SHA"
```

模型代号为 m 或 t。首次逐行验有限值、自然选择、教师输入和两次截断的实际回执，并核对三组差异与控制摘要。私件保留每次自然选择的 ID、隐藏及分数行摘要，重复 ID 原位保留。固定回放只记录有差异的行。distinct 表示自然轨迹中不同 ID 的数量，decisions 统计选择次数，content 排除终止 ID。自选 ID 不充当外部真标签。不得公开私件或原始 steps。保留两个小端 steps 和所有小件后，重读可不带 FP32 表。此时复核停止、反馈、事件与摘要，不重复宣称全词表验证。索引未提供独立进程退出码，故只报告质量差异状态。

### P17 末层首差

```sh
python -IB quality/check.py layer CHECK_LAYER_JSON INDEX_SHA GRAPH_UNIFIED_JSON GRAPH_ROWS_JSON ROWS_SHA MODEL_PLANS --private NEW_FILE
```

仅适用于已审核的短版探针布局。四臂目录与首个索引同级，按原标签读取 exit.json、out、cut17.f32。分别绑定探针库、父版本、程序、提交数、原输入、调用序列、回执和返回流摘要。graph 行清单需独立外封。本入口不重新读取原始隐藏和全词表。遇到位差或残差复算失败返回 2，材料不符返回 1。结果无速度或部署资格。

对第 16 位末层的 11 个截面逐字比较，计入正负零。按实际保存顺序报首差。Gate 与 Up 是同一前驱上的两支，记录顺序不能确定哪一支先引入误差。两处残差用 FP32 加法复核。对 RMS 和末归一化，从 FP64 平方和与回执 epsilon 算参考逆尺度，再检查最近 FP32 及两侧各四个相邻值。命中表示该标量逐项乘后舍入能重现所有输出字。未命中不表示算子失败，此范围只作诊断。不能由匹配的乘数倒推实际归约顺序或指令。

私留四份小截面原件及签件、原始报告、输入与清单。--private 仅留逐段承诺、复算结果和首差，不能代替原截面。比较同一缩放后输入在两种投影宽度下的输出，才能进一步区分上游输入和投影路径影响。

### Compiler

k2rt_quality.gate.assess 保留原 operator、subgraph、model 累进门和独立制证索引。完整案例、实际算序、同步、闭窗和精确输出都须通过。versions.inspect 和 families.compare_versions 将 community、main54、current、fast 作为四个独立来源，和 CPU 提交模式分开。资格、提交、实际设备命中、完成、退场、回退原因分别登记。缺失设备计数表示未知。版本间形状、掩码或算序不同只保留端点对照。单块一致不覆盖全模型。没有真实价格和发布授权。

旧脚本中的版本号与原生符号作为文件及调用协议保留。历史实验和签名证据不需要放进生产模块路径。

### Mini Wiki 单块复核

二线按完整序列合同抽取块，生成上节的 wide.json 或标准 CPU 的 cpu.json 并在控制端独立封签。对已封的小件执行以下命令。SEQUENCE 是包含尾余的完整小端 i32 序列，WITNESS 是冻结的 559 块合并见证（5f73cd9b…），POSITIONS 是所属原片的 positions.tsv。

```sh
python -IB quality/check.py rows wide.json "$WIDE_SHA" out ids.i32 --mini-block 510 "$SEQUENCE" "$WITNESS" "$POSITIONS"
```

块号 c 从 0 至 558，输入为序列偏移 2048×c 的连续 2048 字节，不另加 BOS，不替换首字。首片仅块 0，随后从 1 起每 12 块一片，末片从 553 起共 6 块。510 和 99 分别取 505、97 片。对位置 256 至 510 取标签 512×c+i+1，511 无标签。检查原片完整 TSV 和两串 NLL 摘要后重算 255 行损失。首差仅指所存 NLL 数值首次不等，含归约和记录精度影响。输出仅供私有复验，退出 0 只表示材料闭合。

旧 F16/Q4 为单序列 B=ub=512、四线程、F16 KV、FA 开。原 CPU 默认允许额外 buffer，legacy repack 不能证明逐节点命中。建议先对标准 Q4 CPU B512、width 512、score 复用同一命令，再依次控制 all 掩码和 width 128，最后对 S512 四次 128 的 Stack ALL。score 返回 256 行，只有前 255 行计分。4×128 的 CPU 和 Stack 可用上节同切配对。旧片缺预测 ID 和完整向量，跨旧片仅比较 NLL、PPL，不给 KL、Top1 一致率或单算子归因。旧 8×64、SPLIT 与此路线分开。

### Long 宽批原行

长版沿用上述 compact --wide、rows --against 与 --wide-scores，要求新模型读取器和独立封签。仅 long 可取 768 或 1024，容量等于长度。标准 CPU 使用 batch 512、同宽 128 或 129、同输入同合同 ALL。短版和原有 512 计划不变。两次 Stack 复验须同长度同宽，分别保留执行身份。每行核完整分数摘要，Stack 重复另比隐藏态摘要。首差包含最后无标签的一行。原流复算只给 767 或 1023 个诊断目标，standard 为空。

每波物理键宽随波末向上对齐 256，跨 512 的查询片需要两个键块。129 宽末波分别为 123 和 121。与 512 长度相比，129 宽从第 4 波起切法改变，只有前 387 行同切。128 宽虽前 512 行同切，容量及实际布局仍需另核。这里不做跨长度强配，不推断同算序或 Wiki 全集质量。

### 回收临时大表前后的双进程复核

在受控目录先独立封存模型、程序、环境、计划、实际退出和回执及摘要，关联到同一次运行。持有原流时，按前述 compact 命令为 CPU 和 Stack 各生成一件，绑定 SHA 后再比较。以下命令针对同切 CPU ALL 与 Stack ALL。

```sh
python -IB quality/check.py rows cpu.json "$CPU_SHA" cpu.out ids.i32 \
  --against wide.json "$WIDE_SHA" out ids.i32 \
  --wide-scores cpu.f32 scores.f32 --wide-save losses.json

python -IB quality/check.py rows cpu.json "$CPU_SHA" cpu.out ids.i32 \
  --against wide.json "$WIDE_SHA" out ids.i32 \
  --wide-replay losses.json "$LOSSES_SHA"
```

首进程流式验完整分数后独占新建 losses.json，回读核对并返回 wide_evidence_sha256。第二进程用独立保存的三个 SHA 和六件输入复核，最小集合为两份 compact、两份原 out、共同 ids.i32 和 losses.json。封存运行外证、命令、退出码与两次结果，核对两次 wide 完整相等。仅闭合后由控制端按授权回收本次生成的临时原流。工具不会删除文件。返回 1 表示材料失败，2 仍表示存在位差，须留差异并按原门处理，不能计通过。需复查首差词表值或逐维归因时，回收前另留争议位置的原始两行及各自承诺。

第二进程从 compact 重新计算 NLL 汇总、PPL 和 Top1，按位置重聚合已封 KL、带符号损失差、RMSE 和最大绝对差。首差行由摘要核对，词表列来自首次验流。回收后无法独立重算 softmax、KL 或列差。仅有旧 pair.json 时不可补造逐行标量。Python 可用 wide.paired(left,right,paths,save=path) 和 wide.reaggregate(left,right,path,pin)，原返回结构不变。

Wiki 另保留完整序列、全集见证及对应 TSV，按上节 --mini-block 分臂复核。510、99、471 分别属于 505、97、469 片。三块各按 256..510 汇总，唯一分母 765，按总 NLL 除以 765 再取指数，不平均块 PPL、不叠加诊断行或不同宽度。三块旧 CPU F16/Q4 的 PPL 为 15.09730935 / 18.13502141，仅作所选样本的复算校验，不能代表全语料。旧 CPU、同切 CPU 和 Stack 分开报告。

### Mini 全语料分组

使用二线独立签发的短版 corpus，不能给原 wide76 回执换名。每组复用一个 owner，连续 1 至 12 个完整块。每块按 4×128 ALL 提交，块间截到零。先用 corpus 命令验证 Wiki 原文和完整序列。每组的 positions.json 仍用原八字段，绑定整组输入、两份原始流、真实计划、回执、模型、运行身份与共同合同。合同应固定可执行物、库、模型、环境、输出策略和布局，组号与输入另记。主控另验成功退出和实际准入。

```sh
python -IB quality/check.py compact positions.json "$PIN" out input.i32 scores.f32 group.json \
  --hidden hidden.f32 --corpus "$FIRST" "$SEQUENCE" --helper ./target.so "$HELPER_SHA"
python -IB quality/check.py mini-stack "$SEQUENCE" "$WITNESS" snapshot.json \
  --group group.json "$GROUP_SHA" out input.i32 --table 0 "$FIRST_TSV" --table 1 "$NEXT_TSV"
```

上例表项适用于从块 0 起的 12 块。重复 --group 传入全部成功组，重复 --table 指定对应 CPU 旧片。Windows 长命令可直接调用 mini_stack.collect(sequence,witness,groups,tables,previous=None)，groups 每项为 (私件路径,外签,原回执路径,组输入路径)，tables 为旧片首块号到 TSV 路径的字典。所有文件路径均用 Path。--previous 指定旧快照和独立 SHA，再验已有组并要求严格增加，拒绝重复、串组和替换。输出使用新路径，缺块时退出 2 并给 missing，只有完整 559 块、142545 目标才给 full_metrics。返回 0 仅表示统计完整。

每块留完整输入与分数、隐藏态的三个 SHA、命中数及按 256..510 排列的 255 对 Top1 和目标 NLL。目标取块内下一位，末行及前半段仅验流。分数、隐藏态均逐行验有限性。同步保留 group.json、out、input.i32、外签、原控制记录及完整序列和原 CPU 小件。确认独立复验闭合后再按主控策略回收临时大表。历史 Q4 B512 与 Stack 四波分列，只比较相同目标的 NLL、PPL 和差值，不推断 KL、Top1 一致率或单算子因果。

省略 --helper 走纯 Python。可信 fast75.so 可按原 ABI 用三个同一行指针计算，避免重复存储。可选单臂库沿用 build_cpu.sh 的编译参数，仅将输入换成 native/target.cpp，输出新 target.so，不再额外链接 matrix.cpp。使用 python -IB quality/tests/target.py ./target.so "$HELPER_SHA" 检查原核、独立计算和非有限值。采集期间每块抽查首末行及 256、383、510，另查 510 块的 353、400、413、459 和 99 块的 341。不得以不同评分库续接同一统计。

全量按原 CPU 的 48 个分片边界运行。首组 1 块，然后每组 12 块，末组 6 块。完成后给上面的 `mini-stack` 命令加 `--public-out stack-summary.json`，或在同一进程把已核完整快照传给 `mini_stack.project`。部分结果只保留在私有快照中。

用 `python -IB quality/check.py mini-summary --stack stack-summary.json "$STACK_SUMMARY_SHA"` 对照已核准的外部摘要，重新计算两路 PPL 和 Stack 目标命中数。CPU 使用原 B512，Stack 使用 4×128，均为 Q4_0。两路没有配对的逐词表分布，因此不报告全量 KL 或 Top1 同选率。实际设备身份、完整输出流与回收前的逐行核验仍依赖原始见证。

### 三臂全量摘要

仅在各模型原件全部封闭并独立取得 SHA 后导出。Llama 2 需要原成对文件和外层汇总全部通过。下面的命令使用新文件名，目标已存在时拒绝覆盖。

```sh
python -IB quality/check.py triad --pair l triad57resultl.json "$SUMMARY" positions57l.json "$CHART" \
  --llama-outer outer58l.json "$OUTER" --public-out llama-triad.json
python -IB quality/check.py triad --published llama-triad.json "$PUBLIC_SHA"
python -IB quality/check.py triad --pair l triad57resultl.json "$SUMMARY" positions57l.json "$CHART" \
  --llama-outer outer58l.json "$OUTER" --published llama-triad.json "$PUBLIC_SHA"
```

导出只留语料与模型合同、原件 SHA、覆盖、采集方法和三臂汇总。单用 --published 按外签检查摘要结构、分母、PPL、四类 Top1 和误差范围。加回原件后重新验收并逐字段比对投影，只有这种复验返回 source_documents_rechecked=true。两者均不重读逐位置原表或完整分数。KL 方向为 CPU 到各设备臂，Top1 为同位置两臂同选。stock_native_identical_chunks 仅取原件的整块同字声明，不能从汇总相等推出。摘要不含位置、计时或设备准入。

可改用 --pair m 或 --pair t，或重复 --pair。仅含 Mini、Tiny 时省略 --llama-outer。Mini 保留历史修复社区对照与 CPU 复算方法，Tiny 保留 fresh 口径。单模型摘要只覆盖所列模型，不能代替原三模型联合发布。旧 triad 不指定导出或复验参数时行为不变。

## 三模型 WikiText-2 实测

[公开汇总](k2rt_quality/wiki-triad.json)覆盖同一 Q4_0 模型在 CPU、已修复的社区 GGML 路径和接入 K2RT 的 GGML 路径上的结果。每块独立重置 KV，整块输入 512 行，其中 255 个目标计分。表中 KL 取 CPU 到 K2RT 的方向，Top1 统计这两个后端选中同一词的次数。

| 模型 | 路径 | 完整块 | CPU PPL | K2RT PPL | 平均 KL | Top1 同选 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5-2B | 56d | 559 | 16.585589 | 16.576997 | 0.00548511 | 136380/142545 |
| TinyLlama | 56d | 660 | 20.224877 | 20.230235 | 0.00137440 | 164658/168300 |
| Llama 2 | 56b | 655 | 5.962652 | 5.964262 | 0.00081918 | 164544/167025 |

修复社区路径和 K2RT 路径的原始比较记录确认各模型每块分数字节相同。Mini 复用原社区对照，TinyLlama 和 Llama 2 重新配对。Llama 2 每个后端有 56 份完整执行记录。56b 使用单投影桥，56d 使用分组桥。该结果仅适用于原有 GGML 组合。独立 Stack 走另一条执行路径，须单独比较。公开汇总允许复核字段、分母和统计关系，重新验证逐位置数据还需要原始私有证据。

```sh
python3 -IB quality/check.py triad --published quality/k2rt_quality/wiki-triad.json 8d2d1ea802cc881af9c53acad133618d0ad473a99f45a79ff8e6378b3ad63d94
```

## Mini 原生 Stack 全量结果

同一 Q4_0 权重和原始词元顺序，完整 559 块。块内读出 512 行，取输出位置 256 到 510 对照下一词，共 142545 个目标。末尾不足 512 的 375 个词元不计分。K200 PD0 上的短版 Stack 在组内复用所有者，每块之间将 KV 长度截为零。CPU 执行嵌入查表和 Q6_K 头。48 组实际运行均核对完整输出和目标损失后留下紧凑记录。

| 运行方式 | 总负对数似然 | PPL | 命中真实下一词 |
|---|---:|---:|---:|
| CPU GGML 每块 512 行 | 400342.504809 | 16.585589 | 本汇总未统计 |
| Stack 每块 4 × 128 行 | 400270.803375 | 16.577248 | 64773 / 142545 |

两路分批不同。差值不能归因于单个算子。保留的[分组汇总](k2rt_quality/mini-stack.json)能复算上述指标，无法重建全词表、全量 KL 或后端间 Top1 同选率。每组摘要仅绑定对应私有证据。

```sh
python3 -IB quality/check.py mini-summary --stack quality/k2rt_quality/mini-stack.json 8621c3c7419bb35204723f81097b7e714fdc448e474b013fc53850bab5e47881
```
