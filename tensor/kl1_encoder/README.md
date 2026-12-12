# KL1 驻留激活编码与重构

源端读连续的 `FP32 X[M,K]`，输出行主序 `INT8 Ah[Mphysical,K]`、可选 `INT8 Al[Mphysical,K]` 和原厂 FC 的两个 FP32 最大值数组。使用相同 X 和编码模式的多个投影可以在同一 owner 与有序流中共享这三块数据。原厂 FC 使用 `Ah×Wh`、`Ah×Wl`、`Al×Wh`、`Al×Wl` 各自的紧凑 FP32 结果，设备重构一次写到真实输出行。三项省略 `Al×Wl`，单项直接复制 `Ah×Wh`，持久化权重和 FC 工作区由调用方治理。

## 算术

在一个逻辑激活张量上取 FP32 最大绝对值 `Hmax`，非零时下限为 `2^-111`。`stepH = FP32(Hmax / 127)`，对 `FP32(x * FP32(1 / stepH))` 取最近整数，平局远离零，结果限制在 `[-127,127]`。低位量化对独立 FP32 乘法和减法的残差 `x - float(Ah) * stepH` 应用同一规则。低位最大值用 `FP32(Hmax * FP32(127 / 32000))`，略大于 `stepH / 2`，给高位量化误差和 FP32 舍入留余量。旧三发编码扫描实际残差峰值，两种算术应各自比较完整数值和排序。零输入的两个正最大值均为 1。单级模式的低位最大值也为 1。

NaN、无穷大或幅值超过 `2^126` 时，编码写状态 1、两个安全正最大值和全零码。有效输入写状态 0。调用方必须在完成阶段验证状态，并在状态非零时丢弃当前链的结果。输入永远只读前 `M` 行，码数组的 `[M,Mphysical)` 行全写零。

通用编码使用一次分核最大值扫描，加一次同时写两级码的发射。工作核从同一个本地 FP32 分片计算高低码，省去全局 FP32 残差中间区。短行编码是 M=1、K≤2048 的单次发射，每个实际编码的核读自己的完整短行副本至 LM，自行计算峰值和负责的码片段。短行路径无需核间同步，M=1/K=2048 时 8 个核各读 8192 B。两发路径的暂存区为 4096 B，各核写独占 64 B 记录，后一次发射读取记录。

## 参数和数据视图

镜像入口从 `pc=0` 注册，使用 4 簇 ×16 核。指针占两个 u32 字，尺寸占一个字。所有全局指针 64 B 对齐，活动数据视图在调用方验证容量，并保持互不重叠。镜像注册长度将实际代码向上补至 64 B，补尾写零并全量读回校验。

| 内核符号 | 依次提交的参数 | u32 字数 |
| --- | --- | ---: |
| `k2rt_matrix_scan` | `X, partials, M*K` | 5 |
| `k2rt_matrix_encode` | `X, partials, Ah, Al, metadata, K, M, Mphysical, levels` | 14 |
| `k2rt_matrix_encode_short` | `X, Ah, Al, metadata, K, Mphysical, levels` | 11 |
| `k2rt_matrix_sum` | `P00, P01, P10, P11, Y, M, N, partial_stride, output_stride, terms` | 15 |

- 编码接受 `1 ≤ M ≤ Mphysical ≤ 32`、`K ≤ 16384`，K 为 64 的倍数。`levels` 为 1 或 2。各活动码区需要 `Mphysical*K` 字节，X 需要 `4*M*K` 字节。
- `metadata` 是一个 192 B 的区域。偏移 0 和 64 分别存 16 份相同的 `float` 高低最大值，可作为两级码的原厂 FC `amax` 指针。偏移 128 是 `u32 status`，剩余 60 B 写零。
- 重构接受 `1 ≤ M ≤ 32`，N 为 16 的倍数且 `N ≤ 131072`。两个 stride 以 FP32 元素计，为 16 的倍数且介于 N 与 262144 之间。各视图需要 `4*((M-1)*stride+N)` 字节。每行只读写前 N 个元素，保留行间间隙。`terms` 为 1、3 或 4，多项按参数顺序分别做 FP32 加法。单项逐字复制，包括负零。
- 未使用的低位或乘积指针不解引用。运行时要求合法资源视图时传入独立的 64 B 占位，CPU 回放覆盖未使用指针传空。初次实机应根据实际原厂 FC 能力决定 `Mphysical` 和列切片，镜像形状边界只描述本目录的操作。

## 构建和验证

从项目 `src` 根目录执行以下命令。归档使用既有 P3 交叉构建工具链。同一源码分别在独立的空输出目录用独立容器构建两次。

```sh
bash tensor/kl1_encoder/build.sh /archive.tar.gz /evidence/final-a > /evidence/build-final-a.log 2>&1
bash tensor/kl1_encoder/build.sh /archive.tar.gz /evidence/final-b > /evidence/build-final-b.log 2>&1
bash tensor/kl1_encoder/check_host.sh > /evidence/host-check.log 2>&1
python3 -B -m tensor.kl1_encoder.review /evidence
```

设备实验还需要独立的资源授权、内核准入和输入校验。公开包不包含现场调度器和测试捕获。
