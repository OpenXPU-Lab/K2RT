# IQ57 同回调 owner 增量

只提供单域试验接点，默认未注册。无新镜像、独立运行时、自动回退或调度器。不含模型和现场控制器。

## 接入

在原 provider 单一翻译单元末端包含 resident_iq.inc，使用原 ordered_chain.h、provider.h 和 k2rt.h。已在 SHA256 fdadd204dae87786528b61441ad3d4f5a1c61a3481e314f690dfc4a6600d0fdc 的源码副本上用 g++ -std=c++17 -DK2RT_MOE44_GU=1 -O2 -fPIC -ffp-contract=off -c resident.cpp 编译。仅验证与原 owner 类型和账本兼容，未链接或运行新整图。

1. 原 owner 先行验模型、程序禁单、原码本、ROM、句柄所指的程序与参数和常量回读。在既有预算内单独预约整个借用期的只读权重与独占工作区。注册时不得占用原 17 层，禁止覆盖 WSD 或借出正在使用的工作区。每个新层一个 IQ57Slot，在与 Session 相同的生命周期内保存，销毁在先。父方须串行使用，不得在 invoke 内再调用 attach 或 rows。
2. 在父级通过准入和绑定后调用 slot.attach(session,spec)。Spec.lease 包含原 session.s 对应的 Native 指针、generation、独占预约号、起始非零成功序号和 PD0。Spec.experts 为全层专家数。gu、down 取 GGUF 类型 22 或 18。bank 是两端同序、严格递增的原专家 ID，可仅含预约集合。按 bank 顺序加载原 ID18-R 或 tile21，GU 同专家 Gate 后 Up，Down 独立。Spec.code 按 Role 填入同代真实句柄与含 padding 的 loader SHA，未用项清零。摘要比对不替代父级对句柄和权重的认证。
3. Spec.mem 按 Buffer 枚举填入 20 个 Region，对应 Top8 layout 的各主体，权重按 bank 大小，工作区按上限行数。Region 为原分配 ID、主体字节偏移、主体容量、整分配容量。单一分配可分区，各区域 256 B 对齐且互斥。父级负责物理地址、页、域、护栏及与其他模块的排他性检查。五行样例 62490496 B 含各两侧 256 B 护栏，另需六绑定 25920 B。单域组件折页 65404928 B，合图余量仍需重算。
4. 在原多行资格判定前调用 slot.rows(session,layer,m,ids,coeff,x,y)。返回 1 时继续原分派，包括原 17 层、M1、无 M4、未覆盖权重及不适用输入。0 已提交、核验并发布 Y。负数按原父级首错隔离，禁止重试和回退。接口为内部 C++ 接点，不得将 1 原样转给整图既有 C ABI。现有 M1 和 run_rows 未改。正式图还需父级注册与前端选路，禁止仅通过删除原断言启用。
5. 同一回调 4 至 32 行，每行 8 个不同 int32 ID、8 个系数、2048 个输入和输出 float，均为独立连续主机数组。沿原序编码，按专家、行序聚合，连续四行走 M4，其他走 MAC17。两端逐槽 fold，SwiGLU 和系数汇加走原 combine。主机只上传 X、补齐系数和两个清毒状态区，共每行 10752 B。一次流末等待后下载状态和 Y，每行 10496 B。检查全部状态字、填充、有限值和计数再发布。状态失败后不自动修复。构造、提交或计数失败须由父级保留故障及资源直至退场。运行时未额外检查每个中间结果，资格窗口必须独立全读。

## 复验

用已有 Top8 源码包 f9323d7e4b0acf456a07c641e0f108c14ff238982e4e417639184a5c97b41d1f 和相应 K2RT compiler.v04。从源码目录执行以下无设备命令。

```sh
g++ -std=c++17 -I"$HEADERS" -DIQ57_PLAN_TEST -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -fno-fast-math -shared -fPIC -O2 test_owner.cpp -o plan.so
python3 -IB selftest.py "$K2RT" "$TOP8" "$PWD/plan.so"
```

plan.so 仅用于指令和故障注入。每个样例比较所有参数的种类、句柄、offset、bytes 和次序，另测 18 个错代、序号、域、内存、句柄、缺专家、非命中、发射及状态分支，成功后重放同一序号也须拒绝。真实数据由父方替换 selftest 中的合成数组。非 IQ57_PLAN_TEST 构建把 test_owner.cpp 链至原 Native 库，以 bridge.check 传原 owner 表，比较 Y 和原 20 区。bridge 是宿主测试工具，禁止作为现场入口。

## 独立实测验收表

|检查项|离线结果|实机待填|
|---|---|---|
|原图接口|原 owner 副本编译通过|新 owner 全量身份、空闲页、预约、前端回退|
|四组真实计划|249、259、239、259 发逐项匹配|各自完整全字、保护和关闭|
|五行 IQ2_S|模拟 A 267/1 与 B 249/1，10240 字一致|原始回调、全部 Q、P、尺度、状态、H、Y 和原顺序|
|五行 B 额外 I/O|53760 B 上传、52480 B 下载|按独立账本核实四上传三下载|
|混合及 XXS|仅真实命令比对|分格式先补逐字与边界|
|退出与收益|无硬件定价|三域原始计数、首错、退出，同输入双序无诊断另测|

本次没有 K200 整链资格。禁止把 CPU 模拟器作为设备执行库或把组件 Native17 代替原图 Native96。
