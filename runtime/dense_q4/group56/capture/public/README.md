# FIRST56 首投影复用候选

针对 FFN 和 GQA 的三个 Common Q4_0 投影，保留 V7 原权重、原量化和原同步 matmul。只改宿主 Common 实现并添加显式 C++ 接口，设备程序保持修复版 374 项原件。跟随父包使用 K2RT workspace 和外部设备端点，无新增池或驱动绑定。默认仍选 original。严禁用该增量替换已签 DSO 后沿用旧验收。

## 原理与约束

原共享路径先量化 X 并等待，再用租约投影 Gate 或 Q。候选用普通的 Gate 或 Q 直接投影。同步返回后从同一工作区接管刚用过的量化缓冲区，检查原始代次、模式、组件、实际地址、容量、行数及同步计数。Up 或 K/V 仍走原 shared。Down 重新编码真实 H。首投影的同步仍然存在。不得跨请求、跨写入、跨工作区缓存量化结果。投影以外的输入、输出、尺度、SwiGLU、权重和生命周期条件见父包。

仅支持 K2048、首投影 N2048/5632/6144、M1..512，F32 连续行，单域、同步、空闲、无分析、无外部 lease。M1 选 slot57，1 个分量，PP 仅允许 slot62 即 mode2，2 个分量。slot62 原函数在尺寸受支持且逐行 SDNN 打开时才发射并返回 2。本增量同时检查配置、物理发射调用点和普通投影结束点。拒绝特殊 PP、TP、异步状态及不满足条件的首投影。调用者保证参数合法，所有拒绝分支按整组作废，尤其首投影可能已经写入 Y。Common 的 abort 约定保持不变。不能将本版与另一个 Common DSO 混装，K2RT 和 GGML 导入同一个运行时 mutex。生产构建统一使用增量头。

## 可复建输入

以父包根为 BASE，先完成父包 FFN、QKV 和 1.1 接口离线门禁。需要原库源码 1fbe0d8c，修复的 374 个程序，以及 HPC54 AUTO 和 EVO55 公开源码增量。保留上游 [MIT 许可](../../public/LICENSE.kunlun)。Common 变换和新增实现为 MIT，K2RT 适配和测试按 Apache-2.0。所有构建仅在临时副本进行，输出目录为空。

```sh
D=$BASE/capture/public
bash "$D/build-lib.sh" "$LIB_SRC" "$FIXED" "$AUTO54" "$EVO55" "$LIB_OUT"
# 建立独立的开发前缀，KL 内仅放修复版程序。保留原 SONAME 的链接。
cp "$LIB_OUT/a/libkunlunk200.so" "$KL/lib/libkunlunk200.so.0.7.22"
cp "$LIB_OUT/a/k200.h" "$KL/include/kunlun/k200.h"
bash "$D/test.sh" "$BASE" "$K2RT" "$KL" "$DENSE11_INCLUDE" "$DENSE11_LIB" "$OUT"
```

编译脚本复用父版的原生测试程序，检查 DSO 双编字节、安装后镜像集、ABI、真实离线设备规划和 C++ 标记算术。模拟引入真实 first56.inc，附加故障注入覆盖错分量、错尺度地址、缓冲区不足、重复量化及漏等待。生成的三个头在 OUT/include。使用与父版 v1.1 相同的 Group，选 `k2rt::ffn56::Mode::capture`。此模式的 Evidence 分别是 FFN 3/0/1/0，QKV 3/0/2/0，顺序为投影、准备、共享消费、拒绝。通过 `kunlun::common_q4_counts56()` 取得线程内差值，m1/pp 是 V7 对应量化 launch 调用，ready 是显式准备的 xpu_wait，done 为同步 V7 投影尾等待，handoffs 为首投影交接。计数不覆盖 SDK 内部等待或所有物理队列命令。

## 主线独立实机验收

按父版命令行分别使用 ffncap56 和 qkvcap56。两臂都用同一新库。A 为原共享，B 为首投影交接；原始无共享基线仍用父版独立核对。相同输入逐字核验 A 对父版共享结果和 B 对 A。要求所有行、所有中间区、守卫、X 回读、代次与后端检查均通过。按控制器明确绑定 DSO 和修复镜像集，诊断 check 先行，完成后另开无探针 timing。不可混用其他 profile。A/B 都有 3 次投影等待，FFN 同为 2 次量化，QKV 同为 1 次。A 有额外 1 次准备等待，B 有 1 次交接且准备等待为 0。SwiGLU 的等待单列，不在 done 内。测试输出包含已核对的计数与两序纳秒事件。仅用真实板端同窗数据判定是否值得采用，未实测不得称为加速或并发。
