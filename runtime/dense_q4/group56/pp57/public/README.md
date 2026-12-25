# K2RT PP57

默认关闭，依赖 GROUP56、ROOTS56 与 FFN57 源包。FFN57 的 SHA256 为 315bb8defce5c127fc93b5f55209c851a53e5700e0c9bfee9ed5d4c1efd42583。按父版 README 在隔离树展开后核 SHA256SUMS.pp57。此增量采用 Apache-2.0，保留父版 Common 及 GGML 的许可证和声明。无设备镜像、模型或独立运行时。

    p="$base/pp57/public"
    bash "$p/build.sh" "$base/ffn57/public" "$base" "$k2rt" "$kl" "$layer56" "$project" "$queue" "$duo_include" "$front_tar" "$out" d "$layer56b" "$layer56c" "$layer56d"
    bash "$p/test.sh" "$base" "$k2rt" "$out" "$original_ggml_kunlun"
    python3 -IB "$p/test_proof.py" "$incoming"

变量沿用 FFN57。选择严格 QUEUE56 Common，使用相同镜像及原 W8 PP。首次配对固定 56d scratch、model、PD0、K2RT_KL1_GROUP=duo、K2RT_KL1_FFN57=0、激活共享。仅变 K2RT_KL1_PP57=0/1。仅验收 K2048、N256/5632/6144、M2 至 512 的单块双分量 F32 输入。目标是将已编码的剩余投影纳入 Dense 所有权，保留原有提交及等待边界，无加速主张。

Dense 上下文在 k2rt_dense_pp57_scope 开关间记录 GROUP56 CAPTURE 的 X 范围、根、代次、借用快照与消费次数。原图实际到达 K/V 或 FFN 另一支时才可经 run_roots 提交 K2RT_GROUP_PP57。延续单 owner 单线程、代次不回绕、图内只借用的约束。前置不匹配保留原路径，原生提交后不重试。按原库执行 common_q4_matmul_shared，不复制中间量，不重编码，不移过其他节点。PP 所有权计入 dense_submissions，保留 prepared_matmuls。采集 K2RT_PP57 行，不能仅据 prepared_pp 降低判为命中。

原身份、环境、物理队列、退出核验保持独立。在两臂分别调用 proof.review(record, lines, enabled, ffn57, scratch56, model56, mib=..., model=True)，其中 ffn57 是父版 replay.py。再用 proof.verify(off, on, ffn57) 校验同输入全词表、设备发数、工作区计数及借用次数守恒。此计数门专用每提示一次 PP 并在最后一层取末行的父版批次。其他批次需另行核对逐图分组。

宿主 54 次接纳、90 次负控含 12 次后端失败。test_proof.py 读取原始 joint56m/t.json 验证父版后仅在内存模拟计数转移，分别 23 个反例。实测父版 Mini 82299 发，尚余 875 个 PP，Tiny 18891 发，尚余 195 个 PP。预期接管分解为 Mini 588 KV 和 287 FF，Tiny 132 KV 和 63 FF。以上分解是验收预期，未以模拟记录代替实机。
