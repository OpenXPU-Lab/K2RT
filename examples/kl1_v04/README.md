# KL1 v0.4 原生分级复验

从源码根目录调用 `python3 -B -m examples.kl1_v04.run`。设备执行由窗口负责人完成。控制器负责持锁、检查设备身份与健康、采集物理队列计数、终止失去进展的任务，并检查进程退出后的资源释放。应用接收已核验的设备授权和 provider 摘要。授权文件是 JSON 数组，每项包含 `pd`、`ordinal`、`generation`、`pci` 和 `model` 五个整数。一个调用只打开计划需要的域。Linux x86-64 使用 Python 3.10 或更新版本，层和整模阶段使用 NumPy。

`--assets` 指向未改动的 v0.3 `evidence`。需要 `runtime/images.json`、`ops/build-a/*.bin`、`quant/build-a/*.bin`，以及使用的 `single`、`graph` 或 `last` 目录里的 `plan.json` 和 TSV。整模和层使用原始 Q8_0 GGUF，`--reference` 指向 `prior/float64`，其中包含原始 `run.json` 和六个 NPZ。加 `--preflight` 只解析并核对归档，打印分配、计划、镜像和提交摘要。实际 GGUF 和 provider 的摘要在设备打开前核对。

```sh
python3 -B -m examples.kl1_v04.run \
  --assets "$assets" --stage component --on-pd 0 --preflight

python3 -B -m examples.kl1_v04.run \
  --assets "$assets" --stage component --on-pd 0 --repeat 2 \
  --native "$provider" --native-sha256 "$provider_sha" --grant "$grant" --out "$fresh_run"

python3 -B -m examples.kl1_v04.run \
  --assets "$assets" --stage layer --on-pd 0 \
  --weights "$gguf" --reference "$float64" \
  --native "$provider" --native-sha256 "$provider_sha" --grant "$grant" --out "$fresh_layer_run"

python3 -B -m examples.kl1_v04.run \
  --assets "$assets" --stage model --profile single --steps 6 --repeat 2 \
  --weights "$gguf" --reference "$float64" \
  --native "$provider" --native-sha256 "$provider_sha" --grant "$grant" --out "$fresh_model_run"
```

`component` 比较设备加法的 2,048 个 FP32 结果和保护区。`layer` 用原始词嵌入和第 0 层权重执行 19 次启动，对照层输出与 K/V。`model` 的 `single` 在 PD0 执行整模，`graph` 在两个 PD 之间显式宿主中转，`last` 在跨域路径仅物化每次调用的末行词表。每步均需通过设备提交计数、传输计数和浮点比较。一次完整请求对原始 28 个提示 token 做前填，并把 device logits 的实际贪心结果依次作为五次解码输入。`--capture-layers` 增加边界同步、全层下载和第 0 层 K/V 对照。

`--panel prefill`、`--panel decode` 或 `--panel both` 选择归档面板候选。另需 `panel_build_final/{a,b}` 下两次独立构建的 `panel_{0,1}.{bin,elf}`。先用 `--stage component --panel prefill` 和 `--stage component --panel decode` 分别核对两个镜像。`--stage layer --panel prefill` 使用真实权重核验第一层。整模面板包含一次性的 Q8_0 物理重排，两个阶段同时启用时共用一份面板权重。只启用一个阶段需同时驻留原始与面板权重。这个比较应先核对预检中各 PD 的分配预算。前填请求在 `last` 配置的词表末行使用单行投影镜像，面板选择以实际投影行数为准。

`--workers full` 使用原始 Q8_0 布局，选择启用 64 个逻辑 worker 的候选投影。需要 `quant/{build-a,build-b}` 下两次独立构建的 `gemm_q8_full.{bin,elf}` 和 `gemv_q8_full.{bin,elf}`。先用 `--stage component --projection prefill` 或 `--projection decode` 比较相同真实 Q 投影。应用从原始嵌入和 RMS 权重构造投影输入，并按 FP64 独立计算参考。默认 `--workers standard` 提供同形状对照。`layer` 和 `model` 同样支持候选，分配与权重字节数保持原始布局。

`--simd-v2 REVIEW_DIR --simd-v2-review-sha SHA256 --simd-max-terms 117440512` 选择独立复核的 SIMD v2 镜像。投影权重在装载时一次重排并常驻，设备激活继续使用原始行主序。从每次启动的 N×K×T 项数预算切分输出列或输入 token 行，设备直接将结果写入原有输出行跨度。整模保留前填和解码的连续请求计时、词表比较和实际设备计数。`machine/simd_v2_window04.py` 在交付前运行本地预检，并用展开后的实际启动数配置窗口监控。

`--trace-ops` 为层或整模中的每个设备启动单独提交并等待，记录镜像、全部参数范围以及耗时。第一次诊断可以使用 `--stage layer --trace-ops`，这样只增加首层的 19 个明确同步点。真实请求计时使用默认的域尾等待模式。

`--profile single-last` 同时核对 `single` 和 `last` 的归档权重来源、末行位置和投影标量，在一个 PD 上只计算最后一行词表。`--tile-output 4096` 将末尾词表投影限制为每个启动至多 4,096 个输出列。每个切片相邻且无重叠，复用同一行输入。多行投影完成后按块重组已经下载的 logits。单行使用原有连续内存布局。

`--stage mixed --profile graph --workers full --mixed-calls 6 --tile-output 4096` 加载 `mixed_final/receipt.json` 和 `live-{0..5}.{json,tsv}`，以两个真实输入和独立的 KV 槽连续运行。除 `--reference` 外，还要求 `--reference-b` 指向原始权重独立 FP64 的第二条请求目录。`--reference-b-sha256` 可指定已独立记录的 `run.json` 摘要。六步包括两次独占前填、一次单请求解码和三次历史长度不同且交替行序的共同解码。选择八步时，还核验第一条请求继续解码和第二条请求结束后重用其物理槽。共同解码的分子和耗时在 `mixed_generation` 单列。`--capture-layers` 在独立诊断中比较两条请求的全部层输出和首层 K/V。

`machine/dataparallel04.py` 将同一个完整模型分别放在两个 PD，以两个进程和独立的 KV 处理同一组固定输入。两个进程均完成模型上传和所有参数实机预检后，由协调器发出同一单调时钟的启动信号。两个请求都完成计时后才进入独立数值比较。默认 `single-last`、64 逻辑 workers、六步并且词表输出不切片，每个 PD 应有 4,554 次设备启动。共享窗口的入口为 `machine/dataparallel_window.py`。

`python3 -B -m examples.kl1_v04.qwen_iq --assets PLATFORM_EVIDENCE --preflight` 核验独立的 Qwen4 IQ2_XXS × Q8_K 分组下投影。第一个 32 行切片复用历史实机通过的 k5 原始镜像、8 个专家的原始量化块、真实路由和 Q8_K 激活。`machine/qwen_iq_window04.py` 先做零提交绑定回读，再提交首个切片。加 `--full` 时，64 个同形状切片覆盖全部 16,384 个 FP32 输出字，并重建原始专家选择顺序。

`events.jsonl` 保存当前进程、授权、实际 provider 与镜像身份、阶段计时、启动和输入输出传输。`request_wall_ns` 覆盖完整已加载请求的前填和连续生成，`application_ns` 覆盖单次调用的输入准备、上传、设备提交、等待、结果下载及选词。独立数值比较和压缩留档在请求完成后执行。`submit_and_wait_ns` 为宿主持钟观测，包含同步等待和跨域中转。设备物理计数和传感器记录由外部窗口证据补全。所有提交的标量和设备物理地址区间在首个图启动前预检。原厂函数句柄缺少已核验的退休接口，结束事件会保留 `close` 状态和待外部确认的设备所有者。`workload_pass` 只覆盖应用验收。
