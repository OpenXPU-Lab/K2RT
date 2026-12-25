# DUO56 · K2RT V7 双矩阵投影

这是 FIRST56 的独立增量，沿用原始 Q4_0、K2RT 1.1 owner 和修复后的 374 项程序。Common 代码和变换为 MIT，见 [上游声明](../../public/LICENSE.kunlun)。K2RT 测试和调度代码为 Apache-2.0。输入库对应 UnagiDojyou 0.7.22 的 1fbe0d8c 源码。所有变换应用在临时副本上。

## 适用范围和边界

仅限 K=2048、M=1、F32 连续设备行、V7 通用路径。FFN 的 Gate、Up 具有相同 N=5632 或 6144，QKV 的 K、V 具有相同 N=256。每个投影的打包矩阵和通道尺度独立。两矩阵共享同一行 slot57 的 q、scale，保留各自的输出地址、权重地址和 ws 地址。调用既有 slot59 的 n_mats=2，第三矩阵的 y、W、ws 传空。64 个 K32 块内按原顺序归约。原 Gate→SwiGLU→Down、Q→K/V 的依赖不变。SwiGLU 同时消费 Gate 和 Up，Down 重新量化 H。

| N | 单矩阵权重及 K32 尺度 B | 单份 ws 和各自 Y 的大小 B | 两矩阵每 cluster 的 N64 tile 数 |
|---:|---:|---:|---:|
| 256 | 294912 | 1024 | 2 |
| 5632 | 6488064 | 22528 | 44 |
| 6144 | 7077888 | 24576 | 48 |

audit.py 核对上游源和已修复镜像身份，逐一检查两矩阵 W、S、ws、Y 的区间、槽位、分工和覆盖。每形状 5 处负控。launch-test.inc 用 14 参数模拟检查 slot59 的实参和顺序。宿主检查不证明设备计算结果。

## 离线重建

使用 FIRST56 同一组输入和工具链，在独立开发前缀 KL 里放修复后的程序和所需头文件。BASE 下保留 public、gqa/public、v11/public、capture/public、duo/public 各源码目录和许可，LIB_OUT、OUT 是不同的空目录。

```sh
D="$BASE/duo/public"
python3 -IB "$D/audit.py" "$LIB_SRC" "$FIXED"
bash "$D/build-lib.sh" "$LIB_SRC" "$FIXED" "$AUTO54" "$EVO55" "$LIB_OUT"
cp "$LIB_OUT/a/libkunlunk200.so" "$KL/lib/libkunlunk200.so.0.7.22"
cp "$LIB_OUT/a/k200.h" "$KL/include/kunlun/k200.h"
bash "$D/test.sh" "$BASE" "$K2RT" "$KL" "$DENSE11_INCLUDE" "$DENSE11_LIB" "$OUT"
```

保留原 SONAME 链接。OUT/include 生成 ffn56.hpp、qkv56.hpp 和 chain56.hpp。生产调用延续 [v1.1 接口](../../v11/public/README.md)，一行可选 Mode::duo。多行和尾行按合同选择 Mode::capture 或现有模式。真正的 GGML 接入另见 [group56](../../graph/public/README.md)。bench 使用独立的验收版 owner，不加入生产库。

## 组件验收

主线在独占环境设置 DENSE54_LIBRARY_REALPATH、DENSE54_XRE_REALPATH、DENSE54_XDNN_REALPATH 和 DENSE55_K2RT_REALPATH。诊断注入观察器时另核 DENSE54_AUDIT_REALPATH。先用 check，计时另启进程用 timing，关闭观察器。每个输出前缀只用一次，保留原始实物、动库及程序身份和健康检查。

```sh
ffnduo56 check "$PCI" 6144 1 G.q4 U.q4 D.q4 X.f32 "$OUT1"
qkvduo56 check "$PCI" 256 1 Q.q4 K.q4 V.q4 X.f32 "$OUT2"
python3 -IB "$D/results.py" CHECK.json TIMING.json
```

FFN 也允许 5632。A 为三个独立投影，B 为 capture，C 为 duo。FFN 的 slot57 次数为 3/2/2，slot59 为 2/2/1，另有 Down slot64。QKV 的 slot57 为 3/1/1，slot59 为 3/3/2。三臂投影尾等待分别为 3/3/2。以上只计指定入口，SDK、首次分配、SwiGLU 的额外操作需另核。程序每次回读所有中间与最终输出和保护区。check 保存 FFN gate/up/h/y 或 QKV q/k/v。timing 的 FFN 只保存 y。计时只覆盖 run 入口到同步返回，上传、写毒、读回及关闭另列。结果工具丢弃开头 ABC，分列 ABBA、BAAB、BCCB、CBBC、ACCA、CAAC 的两次总纳秒和相对变化，不混合方向，不外推模型收益。
