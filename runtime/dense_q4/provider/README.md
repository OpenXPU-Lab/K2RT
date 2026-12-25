# 受管单投影

`managed.hpp` 是原 Dense 1.1（也接受 1.2 的 base）与 Model 1.0 C 表的 C++17 适配层。调用者提供与现有 Runtime 一致的表。它不新建 owner、执行线程、工作区、设备队列或 ABI。默认由前端保留原路径。头文件包含目录为 `include` 和 `runtime/dense_q4`。

## 单次借用

仅限当前进程、原线程、选定 PD0 且持有同一个 Common 的 runtime_mutex。在选定普通 F32 投影后，调用端必须把设备 Q4_0 视图与实际底层 `native.info().k/n`、原物理起址、payload、完整矩阵维度、紧密行和可用存储范围逐项比对。Model v1 的 state 没有维度，容量相同不能证明形状相同。X/Y 与权重原根须在整个调用期间保持有效。使用原 Dense 1.2 租约时先以活令牌做 root_view，不能把裸地址当成令牌。

```cpp
#include "provider/managed.hpp"
// api 是原 Dense v1.1 表，models 是 Model v1.0 表。
// token、ref、x、y 来自本次绑定，k、n、m 已通过实际矩阵和物理视图检查。
const auto r = k2rt::q4::project(api, ctx, models, token, ref, k, n, m, x, y);
if (!r.completed()) return r.status;
```

前端应对未选择、非普通投影、无已注册模型、已准备激活和组调用分别保留原分支并独立记账。未登记的 56b 借用权重没有模型令牌，不能伪造代次或改称受管。对有令牌的普通投影，入口先验 C 表身份、状态、代次、表示、部署策略、原始与打包容量、跨度及模型对象同一性。真正的设备指针、别名、活根、调用线程、设备号和执行由原 Dense.run_device 终验。其调用成功才允许使用输出。任何非 OK 都要保留失败并终止该调用，禁止重试、救援重算或把写过的目标当作有效值。

- `entered` 只表示调用了 run_device。原生入口也可能因参数错误在发射前拒绝。
- `completed()` 表示返回同步成功，按 M1 或多行分别计入原 Graph ordinary。原 Dense.stats.submissions 增量应等于全部成功普通投影数，包括原有未转接的普通投影。prepared 与组图保留原工作区账本，不并入本入口。
- `route` 是模型存储位 V7、Wave102、Wave60。不能以它证明 W8 展开、L3 命中、物理发射数或实际快路。RSS、HBM/L3 及根峰值分别取现有 Dense.stats、root_stats 与上层统计。任何额外传输、重新上传、部分失败必须另列。
- 每次新增同锁的 state、plan_device 和 borrow_common 主机检查。三个入口不调度投影，不读回设备张量。性能需另做无探针的同合同配对。

## 适用算序

沿用原 Common 5287d3c3 的 common_execute 和 Dense 的 policy。受管模型要求 V7、K 为 32 倍数且不超过 16384，N 为 64 倍数且不超过 16384，1 到 4096 行。模型登记时按原始 layout 和 scale_order、大小与地址验收。HPC54、替代 PP_W4/PP_W8 表示被原策略排除，原模型登记后保持配置不变，不能更换 DSO 或环境来重解释权重。这里传空 tensor name 查询同库打包大小，只适用于该合同。

普通 M1 非 Wave60 路径沿用 V7 原归约。多行及 Wave60 的 M1 在原 F32、W8_PP 与权重准备资格齐备时可走 W8 路线。PT 还受 W8_PT 和元素数整除条件约束，逐行尺度、实际 SDNN 量化路径、L3/后备分段均服从同一工作区状态。入口不假定开关等于实际命中，也不改变 W8 展开、舍入和同步。程序目录另见 [镜像校验](../IMAGES.md)。

## 验证

```sh
python3 -IB runtime/dense_q4/provider/test_fixture.py
bash runtime/dense_q4/provider/test.sh NEW_OUTPUT
bash runtime/dense_q4/provider/test.sh OTHER_NEW_OUTPUT COMMON_INCLUDE XRE_INCLUDE RUST_SO
```

第一项只验证衍生源码与错误输入。第二项只需系统 C++17 和仓库头，仿真 C 表覆盖非零偏移、过期、错域、截短、借用不符、后端错误与单次进入。第三项另需 SDK 头与当前 Rust 库，复用原 Dense 模拟测试并插入同输入直连与受管对照。实际编译原 Dense、Model 和 Arena，以原 Common/XRE 替身核 M1、17、128、512 的输出、调用、无输入传输和写后失败。以上测试均不证明设备精度、质量或速度。
