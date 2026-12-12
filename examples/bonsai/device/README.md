# K2RT Q8_0 借用页的设备注意力

该目录使用已验证的同步张量 API 1.0，逻辑卡 0 只启动 PD0。GGML 0.27 的 llama-prism 承担 PTQ1_0 模型加载、分词、投影、GDN 和原生 Flash Attention。每次 Flash Attention 完成后，CPU 逐点验证借用页实现。设备版本同时进行 K2RT 计算，验证后用设备返回结果继续图执行。计时包含原生、CPU 和设备三套注意力。该诊断入口没有消除原生计算，不用于性能对比。

## 存储与计算

K/V 页由 GGML CPU 持有，Q 由同一版本的 `traits->from_float` 生成。缓存中的 Q8_0 每 32 项使用 34 B，每头 256 项使用 272 B。每个物理页最多 256 个位置。公共 `runtime/kv_cache/resident.hpp` 借用页表，一次使用一组 KV 和最多 128 个查询行。对于 24 个查询头和 4 个 KV 头，每组连续 6 头，当前整图入口限每块 21 个位置。头宽必须为 256。按绝对位置从第 0 页到当前有效行遍历，物理顺序可以变化。

每个不超过 128 行的 KV 子块在主机按 FP16 尺度解成 FP32，Q 只在每组开始时解一次。没有读取或展开模型的 PTQ1_0 权重。K2RT 在 PD0 运行 LINEAR、SCALE、ADD、SOFTMAX_LAST 和 MM，使用固定 128 行，掩码屏蔽填充和将来位置。每个子块显式回读缩放分数、概率与局部 PV，核验全部被掩码的概率为零。主机按有效分数计算局部 log-sum-exp，按全局归一化权重合并各页的 PV。只把通过逐元素门的结果写入模型。逐项上限为 0.0005 × (1 + |CPU 参考|)。全词表的重复生成要求逐位一致，独立 CPU 与设备版本另报差异。没有把 FP32 计算称作原生压缩算子，KV 没有在 HBM 跨步保留。

## 构建与复验

在 K2RT 根目录使用独立新输出目录，生产与模拟 worker 分开。prepare.py 读取四个固定 CPU 源文件的适配信息，生成独立的桥接副本。构建脚本不会改写继承的 CPU 版本。

```sh
python3 -B examples/bonsai/device/prepare.py "$NEW_CAPTURE_SOURCE" capture
bash "$NEW_CAPTURE_SOURCE/build.sh" "$NEW_CAPTURE_BUILD"
bash examples/bonsai/long/cpu.sh "$NEW_CAPTURE_BUILD" "$NEW_CAPTURE_OUTPUT" 16 8 8 cpu
python3 -B examples/bonsai/device/oracle.py "$NEW_CAPTURE_OUTPUT"
bash examples/bonsai/device/build.sh "$OUT" "$RESIDENT/bin"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Iinclude examples/bonsai/device/boundary.cpp \
  -L"$RESIDENT/bin" -Wl,-rpath-link,"$RESIDENT/bin" -lk2rt_tensor -o "$OUT/boundary"
LD_LIBRARY_PATH="$RESIDENT/mock" "$OUT/component" "$NEW_CAPTURE_OUTPUT" "$EMPTY_MOCK" 4 8
LD_LIBRARY_PATH="$RESIDENT/mock" "$OUT/boundary" "$EMPTY_MOCK_EDGE"
python3 -B examples/bonsai/device/oracle.py "$NEW_CAPTURE_OUTPUT" --actual "$EMPTY_MOCK" --groups 4 --page 8
```

捕获为第一个全注意力层（层号 3）的第二块，8 个查询位置对应 16 个有效 KV 行。四个捕获文件、原输入和两次词表快照按 SHA 验证。独立参考用 Python struct 解 FP16 尺度，双精度点积和全局 softmax。另测扔掉前 8 个位置、移除因果限制两个错误实现。边界程序用合成的两页，物理页反序，未使用字节填充为无效尺度。它验证 255、256、257 长度，三行混合因果访问，回滚、重填及九项拒绝条件。边界数据不计入真实上下文长度。

真机只能由指定负责人在已准入窗口内运行，检查实际库、worker、锁、空闲、任务与恢复。首次一个组用 `component CAPTURE RESULT 1 16`，通过后才做四个组拆成两页的 `component CAPTURE RESULT 4 8`，边界独立窗口。组件仅需当前 K2RT 版本的常规 XDNN 操作，不引入自定义镜像。所有 case 的 RESULT 都是事先创建的空目录。使用 `oracle.py CAPTURE --actual RESULT --groups 1 --page 16` 或 `--groups 4 --page 8` 核对数值与统计。数值或健康门失败时停止扩展。

短整图版本使用 `full/bonsai MODEL PROMPT 16 4 512 8 8 RESULT tensor`，固定双线程，环境只允许对应的 resident、纯 CPU 0.27 和 SDK 的运行依赖，无旧 R3 自定义路由。模型与主提示见 CPU 版本的 cpu.sh。独立复算运行 `python3 -B examples/bonsai/device/review.py --actual RESULT --cpu CPU16`。不带参数只输出计划算量，含 16 个全注意力层、4 个 KV 组、首轮与前缀重用轮的全部有效行和填充传输字节。

## 长查询分块与成本

长窗使用真实许可文档与代码语料 SHA-256 `478ed097b7f621a8a6d281f044373e4e4dcd937badc5d4405594951bb109ff42`。主入口 tensor.hpp 限制单块 21 个位置。另有独立的 tiled.hpp 适配器，保留 CPU 原图 128 个位置，只有额外的 PD0 诊断把查询拆成最多 21 个位置的小块。每个小块复用从位置 0 起的全部 KV，继续按绝对位置施加因果掩码。原始总表、GDN 快照和 native/CPU 参考不变。

```sh
python3 -B examples/bonsai/device/tiled.py "$CORPUS" --new "$TILED_SOURCE" --tensor "$RESIDENT/bin" > "$OUT/tiled-budget.json"
bash "$TILED_SOURCE/build.sh" "$NEW_BUILD"
```

不带 --new 时只重算预算。该分支通过 Linux 目标对象检查，尚未实际验证长窗。按当前密集页处理方式，200000 输入和 4 个内容输出首次到末将调用 547575168 次图，累计 H2D 约 179.52 TB，D2H 约 143.54 TB，远高于 KV 物理容量。该成本来自反复解码、搬运历史以及诊断读回。先用短窗验证设备数值与重用，再考虑压缩 KV 在设备驻留、相邻查询复用同一页、在设备维护跨页归一化和减少调试读回。不能把这一预算作为已经完成的长请求。保留输出空间、完整因果对数、词表、生成 ID 和停止原因。
