# 双 PD 张量与长上下文放置

GGUF 架构和角色检查由 `frameworks/ggml/placement_fields.py` 完成。`capacity.py` 只消费经核对的顺序层、全局存储和状态需求，模型名称仅用于标注。普通计划和多序列分页计划共用一次线性遍历的切点计算。分页模式先计入每个序列的 KV 页、回滚副本和工作区，再比较两种域顺序。联合分页仍要求已实现的 24 个查询头、4 个 KV 头和 256 维 K/V，未增加可执行头型。

`gguf_plan.py` 消费 GGUF V3 的实际张量目录、文件尺寸、数据起点和模型字段。当前接受 qwen35 的 F32、PTQ1_0 权重与周期性的 full attention 布局。它独立核对张量文件范围、attention K/V 投影和 recurrent 卷积形状，再搜索连续层切分，以最小化两端容量占用率的最大值。规划器按 64 B 分配粒度输出每个张量与状态缓冲的 PD、偏移和范围，输入嵌入与首层同端，输出头与末层同端。

```sh
python catalog.py model.gguf catalog.json
python gguf_plan.py catalog.json 200000 --capacities 8455716864 8455716864 --reserve 0 0 --out plan.json
python check.py catalog.json initial.json
```

实采目录对应 64 层、851 个张量。单序列使用 ggml Q8_0 每 32 个数 34 B 的 K 和 V，并按 256 token 分页。16 层保存 K/V，48 层保存 FP32 递归矩阵与卷积状态。200,000 与 204,800 个 token 有独立输出。规划的额外预留量由调用者按 PD 指定；图中间量、预填工作区、Hadamard 辅助数据、通信暂存、程序和 SDK 私有内存都需要另计。输出的 `fits` 只回答输入账目能否放下。执行器还需具备对应的 Q8 KV、GDN、Attention 和跨 PD 运行合同，才能实际生成 token。
