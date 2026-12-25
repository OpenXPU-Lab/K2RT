# 标准 vLLM 推理对标

`models.lock.json` 锁定普通上游 vLLM 0.30.0 sdist 以及两个独立 checkpoint 的权重和推理配置。W8A8 的合同覆盖量化 Linear。非量化层、激活/输出 dtype、KV cache dtype、bias、注意力及实际选用 kernel 需要逐项记录。平台保证只适用于已验收的运行路径。

准备 128 输入、256 输出的六个独立请求可以在无设备环境执行。

```sh
python -B frameworks/vllm/standard.py prepare q3 /tmp/q3-plan
python -B frameworks/vllm/test_standard.py
```

已授权的独占参考硬件可以使用同一上游实现启动。SNAPSHOT 指向对应的完整锁定目录，固定同一个服务名、上下文上限、并发上限、KV dtype、执行模式、预热次数与请求序列。以下是可单独对照的 BF16 组。启动者需保存启动参数、实际 kernel / dtype 及加载权重身份。镜像摘要、显卡型号/显存/驱动与显存高水位应取自同一服务进程。开始稳态采集前以同一负载预热，原始冷启动单独留档。

```sh
vllm serve "$SNAPSHOT" --served-model-name reference --dtype bfloat16 --kv-cache-dtype auto --tensor-parallel-size 1 --max-model-len 9216 --no-enable-prefix-caching
python -B frameworks/vllm/standard.py collect q3 /tmp/reference-q3 --base http://127.0.0.1:8000 --snapshot "$SNAPSHOT" --served-name reference --metrics-model reference
```

同一输出长度下用 `--concurrency 4 --count 12` 或 `--concurrency 16 --count 48` 比较批量吞吐。长前填用 `--input 8192 --output 64`。同样配置可切换至 q25。T4 的计算能力为 7.5，上游 CUDA 平台要求 BF16 的计算能力至少为 8.0。T4 的 FP16 执行应独立配套使用相同 FP16 配置、同一组权重及输出容差的其他设备；实际 kernel 不支持时记为不可运行。7B 权重分片合计 8,708,787,584 B，分配 KV、激活和服务工作空间之前即超过 8 GiB。需要分别记录具体 RTX 3050 SKU 和可用容量。

客户端保存随机种子生成的明确输入 token ID、逐事件单调时钟和输出 token ID，检查服务回传的输入、停止原因、输出长度和最终 usage。TTFT、整个批次输出吞吐及请求完成端点 TPOT 与公开数据同定义。另存单请求最后一次内容事件与第一个内容事件之间的 TPOT。只有独占单并发的同一引擎、两次服务计数差完全吻合请求数和输入数、且无命中缓存时才报告服务端前填率。缺少服务端阶段计数或物理显存记录时相应字段为空。并发请求的前填阶段时长彼此可以重叠。

公开 L4 记录用 `python -B frameworks/vllm/compare_serving.py PUBLIC_EVIDENCE` 复算。它缺少实际 prompt ID、加载权重摘要和显存峰值。K2RT 设备上的全图推理仍须接通标准模型的驻留 Linear、GQA、KV 和输出头，并提供真实执行和数值证据。[上游发行版](https://pypi.org/project/vllm/0.30.0/) · [公开逐请求记录](https://github.com/ish-codes-magic/bytes-per-token/blob/e09097751a/results/raw/m4_production.jsonl) · [NVIDIA 计算能力](https://developer.nvidia.com/cuda/gpus)
