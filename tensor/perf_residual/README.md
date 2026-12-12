# KL1 原厂 INT8 高位与残差投影对照

固定 N=K=2048，逻辑 T=1 或 28。原厂 XDNN 使用物理 M=32，余行补零。原版数值参照为同一组 Q8_0 原始比例与码值解码后的权重，乘相同 FP32 激活，再按 K 升序执行 FP32 乘法和加法。新路线近似此合同，精度需独立报告。

将 W、X 分别按张量最大绝对值除以 127 编码为 INT8，四舍五入的平局远离零。用原值减去高位解码值，再按残差张量的最大绝对值除以 127 编码第二份 INT8。原厂 GEMM 分别计算高高、高残、残高、残残，分别输出按输入比例恢复的 FP32。CPU 以 FP64 相加后转 FP32。三项对照省略残残，四项对照纳入全部乘积。逐项使用宿主 INT32 点积校验设备结果和补零行，重构后报告相对原版参考的 L2 和最大绝对误差。

每组比较先驻留权重和激活。一个 arm 把 1、3 或 4 次提交送入同一流，所有提交发出后统一等待。日志记录提交、尾等、D2H 与宿主拷贝、CPU 重构四段时钟。`resident_to_host_result_ns` 是同一次试验从出发到宿主结果的时间，包含输出保护区与补行的读回。激活预编码、权重预编码、驻留上传和外部逐字核验在这条时钟之外。提交形状操作数和有效逻辑投影操作数分别报告。

主控可以用 `machine/residual05.py qualify TAG --baseline BASE` 执行准入，再用 `sweep TAG --qualified QUAL --baseline BASE` 取得五轮交替顺序样本。首轮单独保留，后四轮取中位数。默认输入与原 `perf_controls` 相同。`--real` 在验证机只读校验预置模型 SHA 后生成 v0.4 首层 Q 投影的真实权重和两组嵌入归一化激活。`--raw` 接收显式指定的行主序 Q8_0 权重及 T=1/28 的 FP32 视图。所有设备执行由共享独占窗口统一审核直至退出。

```sh
g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -DK2RT_RESIDUAL_REFERENCE residual.cpp -o /tmp/residual-reference
/tmp/residual-reference
python3 -B summarize.py RECEIPT_JSON
```

## 设备累加对照

`machine/residual_accumulate05.py probe TAG --baseline BASE` 隔离验证原厂 `fc_fusion` 的同输出累加。探针使用已验的物理 32×128×128，两次均为 alpha=1，先 beta=0 写入，再 beta=1 尝试累加。日志报告相对完整顺序和、仅第一项及仅第二项的误差。历史 alpha=16 与 beta=1 组合的逐位失败记录适用于不同形状和算式，探针单独给出本合同的结果。

`qualify TAG --mode add --baseline BASE` 使用两次冷构建逐字相同的 v0.3 `k2rt_v03_add`，沿原厂 FC 显式流提交且使用独立输出区域。三个 FC 后跟两个加法，四个 FC 后跟三个加法。最终只下载 T×N 个逻辑结果，计时外检查输入、输出护栏和 FC 补零行。原厂累加模式 `--mode beta` 要求同一 PD 的通过探针。两种模式的真实输入须与原残差窗口的权重和激活摘要相同。

设备结果可用 `summarize_device.py` 从窗口回执复算。beta 哨兵通过，而同设备 2048×2048、T=1 的真实三项试验在 2048 个输出中有 1024 个越出整数参考界，已停止此形状上的直接 beta 累加。设备加法保持各原厂 FC 的 beta=0。

## 单发 SIMD 求和

`machine/residual_fused05.py qualify TAG --baseline BASE` 以同一组真实驻留张量验证一个 4 簇 ×16 核的融合求和镜像。三项用两次顺序 FP32 加，四项用三次顺序 FP32 加。各核按连续的 256 个元素搬入和计算，只写一次结果。主机沿原厂 FC 的同一显式流发射求和，在所有 FC 和求和提交后尾等一次，只读回逻辑输出。

用 `build_sum.sh ARCHIVE OUTPUT` 在隔离 Linux 环境分别构建两次，用 `check_sum.sh` 逐字核验多个长度和余块的宿主回放，再运行 `PYTHONPATH=/src python3 -B -m tensor.perf_residual.review_sum EVIDENCE`。设备求和的静态准入、旧逐项相加实机结果及相关日志见证据索引。

## 设备 FP32 激活编码

这项对照使用独立的 FP32 激活编码合同。每一级用全张量 FP32 最大绝对值除以 127，求 FP32 比值后最近取整，平局远离零。一级解码值乘法和残差减法各自按 FP32 完成。权重两级码沿用原 CPU 编码，与前两次实际设备求和对照相同。原 CPU 激活合同对比例、比值和残差使用 FP64，第二尺度向上转 FP32。反例保留两种算式在相同输入的逐字差异。

三个 KL1 发射沿同一显式流写入分核最大值、写高位码与 FP32 残差并扫描其分核最大值、再写低位码。每个分核最大值独占 64 B，后继发射读前序的完整表。一次尾等后核验两份码、残差、两份比例和补零行。通过才继续测从 FP32 激活驻留出发，三次编码、四次 FC、一次 SIMD 求和到 FP32 结果驻留。记录读回作为单独终点。四个 FC 继续用各项自己的尺度和结果区。

`machine/residual_activation05.py qualify TAG --baseline BASE` 验证实际 T=1/28 的新合同，再用 `sweep TAG --qualified QUAL --baseline BASE` 采集热态。镜像由 `build_activation.sh` 两次冷构建，配合 `check_activation.sh` 和 `review_activation.py` 审查。该研究使用真实首层独立投影，同一权重和输入摘要绑定到原残差窗口。

```sh
cd /src
bash tensor/perf_residual/build_activation.sh /pkg/k200-6edbd724-source-build-v3-20261117.tar.gz /out/cold-a
bash tensor/perf_residual/build_activation.sh /pkg/k200-6edbd724-source-build-v3-20261117.tar.gz /out/cold-b
bash tensor/perf_residual/check_activation.sh > /out/host-check.log
python3 -B -m tensor.perf_residual.review_activation /out
python3 -B tensor/perf_residual/summarize_activation.py RECEIPT_JSON
```

构建时把两次构建标准输出和错误分别保存到 `/out/build-cold-a.log` 与 `/out/build-cold-b.log`。原 FP64 路线的离线编译诊断沿用同一归档，入口仅含一个比例、一个量化比值和一个残差表达式。目标 KERNEL 为 17,568 B，反汇编显示编译器链接了 FP64 软件例程。该镜像只用于编译诊断。

```sh
cd /src
source tools/kl1/build_kernel.sh
init_kl1 /pkg/k200-6edbd724-source-build-v3-20261117.tar.gz
build_kl1 k2rt_activation_compiler_only tensor/perf_residual/activation_probe.xpu /out/probe
```
