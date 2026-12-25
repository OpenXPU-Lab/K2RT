# ONNX Runtime 常驻权重整数投影

本模块把外部 ONNX 推理图中的标准 `MatMulInteger` 节点转成 `org.openxpu.k2rt.pool::PooledMatMulInteger`。自定义算子注册在 ORT 的 CPUExecutionProvider 上，内部经 Rust K2RT 池和 KL1 适配器提交 XDNN FC。当前没有通用 Execution Provider、自动回退或设备张量串接。模型其余节点继续由 ORT 处理。

## 接入普通 ONNX 文件

在 Linux、Python 3.10、ONNX 1.19.1、ORT 1.23.2 下，从 K2RT 源码根目录执行下列离线命令。`HEADERS` 含 ORT C API 及 EP 头文件，`RUNTIME` 含已验收的 `libk2rt.so`，`SDK` 含 `xre` 和 `xtcl`。构建脚本检查头文件及 Rust DSO 的 SHA-256，并只对真机库做动态链接检查。

```sh
P=frameworks/onnxruntime/pooled
bash "$P/build.sh" "$HEADERS" "$RUNTIME" "$SDK" "$OUT"
python3 -B "$P/convert.py" input.onnx converted.onnx --pd 1
```

在获准的设备窗口中把 SDK 和两份 DSO 加到加载路径。对已转换的图，Python 接入方式如下。创建会话时就会打开 PD、建立缓冲池并上传常量。

```python
import onnxruntime as ort
options = ort.SessionOptions()
options.register_custom_ops_library("/path/to/release/libk2rt-ort-pool.so")
session = ort.InferenceSession("converted.onnx", options, providers=["CPUExecutionProvider"])
outputs = session.run(None, feeds)
```

- 只处理标准 ONNX opset 10–23、扁平推理图。所有待替换节点须满足固定二维有符号 INT8、B 为不可覆盖初始化器、零点缺省或有符号标量零。M/N/K 仅接受 32/128/128 或 128/1024/1024。转换器检查 B，运行时检查 A，遇到 −128 会拒绝。无匹配节点、动态形状、未经验证的形状、非零或动态零点均失败。
- 模型中的 B 保持 K×N。每个算子独立线程在创建时一次性转置为 XDNN 所需的 N×K，并固定两份输入最大值为 127。K≤1024 时点积绝对值上限为 16,516,096，低于 2²⁴。FC 回读必须是有限、界内的整数才转为 INT32。该上界只保证整数能由 FP32 表示，具体 SDK 算术还要对照原图验证。
- 每个算子持有一个独立 4 MiB arena、唯一流和专用线程。任意 ORT 调用线程同步排队，等待该线程完成上传、计算、显式等待和回读。销毁时由原线程关闭。提交或等待出错时停止复用，未能排空的所有者保持隔离。进程内的最后一次诊断快照只供单个受测算子使用，不能作多会话汇总。
- 创建时上传并回读 W、Xmax、Wmax。每次计算重新借用这三份常量，另上传 X 和已初始化的 Y、Ymax。每段两侧各有 256 字节护栏。诊断路径每轮完整下载六段，检查护栏和所有只读输入，因而包含 W 的反向回读。常驻省去重复上传，仍有宿主与设备之间的往返。

## 分类模型与验收

使用 E. Alpaydin 和 C. Kaynak 的 [UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。`train.py` 校验原始 ZIP，固定随机种子 20261211。第一层 64×1024 使用 ±1 随机投影，第二层 1024×1024 使用 −7 至 7 的稠密随机整数权重。只用官方 3,823 条训练数据估计第二层的 99.5% 分位数并固定除数 117，拟合十分类岭回归头并缩放取整。测试集完整 1,797 条按原始次序将每行 64 个像素计数和标签重编码为 65 字节，训练、标定均未使用这些测试数据。

| 位置 | 执行操作 | 输出 |
| --- | --- | --- |
| CPU | INT32 MatMul、Clip、Cast | 128×1024 INT8 特征 |
| 原图 CPU 或转换图 PD1 | 单个 MatMulInteger | 128×1024 INT32 投影 |
| CPU | 整数 Div、Clip、INT32 MatMul | 128×1024 激活和 128×10 分类分数 |
| 检查程序 | NumPy 整数对照、逐元素比较四组输出、计算 argmax 和摘要 | 仅有效样本计入准确率 |

按 128 行做 15 次调用，末批 5 个有效样本、123 行补零。全部 1,920 行都检查四组输出，`y.bin` 只保留 1,797 份有效样本的十个小端 INT32 分数。独立审查、单批和完整运行分别观测到 PD1 增加 0、1、15 个任务，PD0 增量均为零。单批正确 122/128，完整运行正确 1,755/1,797（97.66%）。所有有效分数和每批中间值的摘要与冻结的 CPU 对照一致。

完整运行的两个会话均关闭图优化并固定单线程。原图与转换图交错调用，顺序每四批按 AB、BA、BA、AB 重复，最后一组只有三批。15 次 `Session.run` 耗时总和分别为 223.191170 和 66.339916 ms。转换会话创建另计 10.161249 ms。转换图内部同步 FC 接口含等待共 1.379961 ms，余下 64.959955 ms 包含 CPU 节点、ORT、线程交接、池操作、拷贝与检查。没有单独测量纯 SDK 调用成本。计时排除训练、离线转换和独立 NumPy 验算，只适用于该模型及该次窗口。

完整会话发生 93 次租约申请、87 次物理区域复用，其中 45 次常驻命中，底层分配一次。首批后 14 批复用 84/84。含创建与护栏的 H2D、D2H 总量分别为 10,903,824 和 26,655,984 字节。退出时已消费所有者，无残余分配。该结果不覆盖 MiniCPM 或其他模型的精度和吞吐。

## 重建与离线回放

本轮训练采用 NumPy 1.26.4，实卡执行采用 NumPy 2.2.6。在完成前述构建后运行以下宿主测试。`host.sh` 会重新训练并逐字节核对模型与输入，加载使用 SDK 替身的插件，测试四个并发调用线程、异常权重和形状、八类故障以及九处回执或输出篡改。训练输入取官方 `optdigits.zip`。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -Bs "$P/train.py" "$ARCHIVE" "$OUT/release"
bash "$P/host.sh" "$OUT" "$ARCHIVE"
```

本次七个发布文件的 SHA-256 列于 `reference.json`。模型权重内嵌在 `model.onnx`。其余文件是 `input.bin`、`convert.py`、`check.py`、`run.sh`、`libk2rt.so`、`libk2rt-ort-pool.so`。保留证据包中的 `evidence/ort-pooled/` 构建与宿主测试日志，以及 `evidence/device/ort-{audit,single,run}-01` 窗口及其外层核验记录。`run.sh` 绑定该实验机的解释器及环境，限设备负责人使用。

以下命令从证据包根目录执行，仅依赖 Python 标准库。第一项检查模型、输入、各层摘要、分数、线程交接、分配与收尾。外层窗口的设备身份、硬件计数及健康状态由 fleet 检查器另行验证。

```sh
P=src/frameworks/onnxruntime/pooled
for s in audit single run; do
    python3 -B -S "$P/verify.py" "evidence/device/ort-$s-01/pd1" "$s"
done
python3 -B -S "$P/test_verify.py" evidence/device/ort-run-01/pd1
python3 -B -S "$P/summarize.py" evidence/device/ort-run-01/pd1
```
