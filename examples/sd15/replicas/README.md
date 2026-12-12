# SD1.5 双请求示例

此示例在逻辑卡 0 中自动分配两个独立请求。每条请求都冷启动 Python，读取同一 SD1.5 检查点，使用空负提示、正提示 `a red ceramic mug on a wooden table`、CFG 7.5、512×512 和 20 步 Euler。种子固定为 `20261109` 和 `20261110`，便于与各自的串行基准逐文件比较。当前示例一次接收这一批两图，要求现场事先准入两个空闲域。单请求不会拆到两个域。

## 复建

从源码根目录执行。需要 Linux x86-64、Python 3.10+、G++、匹配的 XRE/XDNN SDK、已校验的 K2RT 安装目录及原始 `sd15-w53.tar.gz`、`sd15-vae-reference-and-dashboard.tar.gz`。新构建目录必须尚未存在。归档按上一级 `import_sources.py` 固定的完整摘要验证。权重与 SDK 由使用方提供。

```sh
R=examples/sd15/replicas
python3 -B "$R/test_local.py"
bash "$R/build.sh" "$SDK" "$INSTALL" "$ARCHIVES" "$BUILD"
(cd "$BUILD/release" && sha256sum --check --strict SHA256SUMS)
bash "$R/check_admission.sh" "$BUILD"
```

`release/` 平铺两个原生程序、三份共享库、三个 Python 文件和分词器。构建目录另含派生源码、逐件摘要、原生动态符号和加载链。程序沿用安装目录的 Rust 核心、arena 和逐点库。离线测试包含进程失败时回收其他请求、错误域、遗留租约与实际 Rust 池的失败围栏测试。

最后一条命令无需 SDK 或设备。它先在测试 BDF 上模拟跨进程争用，再把生成的 `replica_arena.h` 和真实 Rust 核心接到宿主模拟后端。负控覆盖非 BUSY 错误、已返回句柄的 BUSY、分配失败、活跃租约、围栏失败和释放错误。

## 运行

沿用原工作站的 `~/ComfyUI/venv/bin/python`、`~/ComfyUI/models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors`、`~/kunlun-diffusion-unet-20261109/reference/weights.tsv`、`~/kunlun-diffusion-optim-20261109/W6/vae-device/ref/weights.tsv` 及 `~/kunlun-diffusion-image20-20261109/cpu/` 的参考输入。外层独占窗口负责身份、两把共享锁、显存与主机余量检查、运行监控及退出排空。以下为窗口内的应用调用，输出目录须为新路径，不可注入 `SD15_*`、`K2RT_SD_DOMAIN` 或 `LD_PRELOAD`。

```sh
APP=$(realpath "$BUILD/release")
export LD_LIBRARY_PATH="$APP:$HOME/kunlun-s1/deps/xdnn/so:$HOME/kunlun-s1/deps/xre/so"
/usr/bin/python3 -B "$APP/run.py" "$OUT" --device 0
```

按种子查看 `$OUT/20261109/k200.png` 和 `$OUT/20261110/k200.png`。每条请求独立持有进程树、缓存、临时目录、输入摘要、日志及输出。U-Net 完成并退出后才在该域启动 VAE。两个程序入口、池打开后及退出时都核对当前物理域。原生适配器以当前域建立 Rust 租约，围栏完成后要求单个后备区完全归还。失败时停止继续分配，等待已经接受的兄弟请求退出，批次保留失败记录。

两个域的池初始化都经过同一 PCI 地址上的短时互斥锁。首次打开后，仅当返回 `K2RT_BUSY` 且输出句柄为空时，才在原域每隔约 2 ms 重试。单调时钟的两秒期限限定后续尝试，不会中断已经开始的 SDK 调用。日志 `scratch_admission` 记录物理域、尝试次数和终态。超期、其他错误或失败时已发布的句柄都会直接终止本请求，不重放计算。已发布的句柄由原所有者尝试清理，尚有活跃租约或围栏未成功时不得释放后备区。若释放报错且句柄已清空，不再次释放。异常时还须核对窗口排空记录。

CPU 执行 CLIP、调度表和噪声准备、权重读入及部分格式转换、VAE 输入缩放、检查与 PNG 编码。设备执行 U-Net、CFG、采样和 VAE。每图保留 20 个中间 latent 供审计。未启用预存输入或常驻模型。W53 中的外置 SDNN 内核及 L3 分支已在生成源码时移除。通用 XDNN 路径按 512 行查询分块，在 HBM 中执行 QK、softmax、PV，前馈门控使用 split、GELU、mul。U-Net 暂存池 768 MiB，VAE 暂存池 512 MiB，实际显存还包括权重、SDK 与驱动分配。

## 现场顺序与离线复验

窗口负责人先用 `--control serial` 在 PD0 顺序生成两图，再用 `--control secondary` 在 PD1 单独生成第二图。逐域核对任务、进程映射、采样显存和主机余量，确认后做一次双域准入。双域通过后按 A B B A 独立运行四个新窗口，A 加 `--control serial`，B 省略控制参数。每批均包含两条请求。要保留失败记录，禁止以重试替换。

复验变量均指向相应窗口的回收目录，目录内含 `summary.json`、`samples.jsonl` 和 `outputs/`。严格审计还要求同名相邻 JSON 清单、前后状态、进程与主机记录及两个原生程序的 ldd 日志。

```sh
python3 -B "$R/verify.py" "$SERIAL"
python3 -B "$R/verify.py" "$SECONDARY" --control "$SERIAL"
python3 -B "$R/verify.py" "$DUAL" --control "$SERIAL"
python3 -B "$R/audit.py" --release "$APP" --control "$SERIAL" "$A1" "$B1" "$B2" "$A2"
python3 -B "$R/historical.py" "$W53" "$SERIAL"
```

本轮完整证据目录含首版、修正版及失败窗口，可从源码根目录离线重算。

```sh
python3 -B "$R/review.py" "$EVIDENCE"
```

逐种子比较四个准备输入、全部 20 步 latent、VAE 原始浮点输出及 PNG，逐字节一致才可报告吞吐。另与历史 W53 同种子固定样例比较，保留首次差异和相对 L2。两套算子路径的数值等价性需独立判断。

主指标为每批两图除以从共同入队至最后一个 PNG 关闭的墙钟秒数。另列最后一个进程退出前的吞吐、每个请求从启动到 PNG 的时延，以及从共同入队到其 PNG 的含排队时延。AB 与 BA 分别计算吞吐比，并报告两组中位吞吐之比。该试验衡量一批两个请求的扩展性，不证明单图速度提升或显存物理忙碌率。

## 2026 年 12 月 11 日复核

首版 `sdrep-auto-01` 两图的 U-Net 都完成了 20 步。PD1 的 VAE 在读入 140 份权重后打开池返回 BUSY，少提交 346 个任务。该窗口已排空，整批失败，不计入吞吐。两个 VAE 进程在两份采样中同时出现，现场未记录互斥锁的持有者。

修正版安装清单摘要以 `596cc28f` 开头。两个原生程序更新，三份运行库、分词器及 Python 入口未变。独立准入的两张 PD0 控制与首版 XDNN 控制完全一致。其余 11 张图逐种子与修正版控制比较，每张 26 份文件全部一致。26 次池打开中，`sdrep2-auto-03` 的 PD0 VAE 在第二次尝试成功，其余均首次成功。每张图在所属域实发 123,960 个任务。

| 窗口 | 两图至最后 PNG（秒） | 两图至进程退出（秒） | 吞吐（图/秒） |
| --- | ---: | ---: | ---: |
| sdrep2-serial-02 | 46.3081 | 46.5932 | 0.04319 |
| sdrep2-auto-02 | 26.4422 | 26.7684 | 0.07564 |
| sdrep2-auto-03 | 26.6641 | 27.0051 | 0.07501 |
| sdrep2-serial-03 | 46.3031 | 46.5908 | 0.04319 |

AB 和 BA 吞吐比分别为 1.7513 和 1.7365，中位吞吐之比为 1.7439。计至进程退出的中位吞吐之比为 1.7329。每组四条请求从启动至 PNG 的中位时延从 23.014 秒增至 26.513 秒，含排队时延从 34.669 秒降至 26.514 秒。U-Net 20 步轨迹中位耗时为 19.700 和 19.686 秒。CPU 准备中位耗时为 1.776 和 5.184 秒，与权重预载重叠。

相同输入的历史 W53 使用外置内核。种子 `20261109` 在第一步即出现差异，最终 latent 和 VAE 原始输出的相对 L2 误差分别为 0.009735 和 0.009392，PNG 也不同。上述吞吐比仅比较相同 XDNN 实现下的串行与并发。完整复算结果保存在测试平台 `evidence/review/sd-replicas.json`。
