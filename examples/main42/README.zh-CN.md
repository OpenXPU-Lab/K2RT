# MAIN42 · 双 PD 本机服务

[English and commands](README.md) · [MAIN41 回退与依赖](../main41/README.zh-CN.md)

[实机结果及限制](RESULTS.md) · [逐层权重复用](../main41/native/README.main42.wsd.md) · [Q4 对照](../../tensor/kl1_dense_m1/w13/README.md)

Strata、llama-server 和 K2RT 在同一台 Linux 服务器运行。Windows 只需要访问 API。原生 owner 统一管理两个物理域的 36 个池、镜像、工作区和依赖。保留 22/18 层容量规划。各域依次处理所属层，没有把两个域当作两条并行生成流。

| 选择 | 接管的路由专家 | 每行提交 |
|---|---|---|
| MAIN41 | 17 个 IQ3_S 层 | 52 发 4 等 |
| MAIN42 恢复版 | 相同的 17 层，额外验证微小数能否保持 Q8_K 零码与尺度 | 52 发 4 等 |
| MAIN42 扩展版 | 另加第 3、28 层 IQ2_S 和第 37 层 IQ3_XXS | 新增三层各 52 发 1 等 |

扩展版显式选择纯量化层。两个 Gate/Up 半区可来自不同分配，运行时按本次真实 Top8 路由寻址，无需逐步上传专家权重。新增层尚未体现整图提速。Embedding、PLE、路由、共享专家、其余专家、GDN、HC、注意力、KV 和输出头仍由 CPU 执行。设备检查出错会终止请求，不会隐式重算。CPU 版本可以独立启动。

## 部署和验证

1. 按 [MAIN41 安装说明](../main41/README.zh-CN.md) 准备模型、PLE、前端、缓存和授权运行环境。使用 [MAIN42 引擎](graph/README.md) 生成带采样记录的 SSE 服务，对新引擎重新生成身份清单。
2. 参考[原生构建说明](../main41/native/README.main42.md)。恢复版新建空附加层计划，构建时设 `K2RT42_Q8_RECOVERY=1`。扩展版用单独目录和 `--layers 3 28 37`，依赖独立镜像和 ROM。原有库保持可用。两种配置不能混用。
3. 按[英文部署命令](README.md#deploy) 设置环境变量，使用已取得独占权的现场控制器启动。服务绑定回环地址，先取模型 ID，再发送流式请求。窗口名仅用于记录。关闭时由控制器通知进程退出，并核对原生 owner、两域会话、HBM 和全部 16 个队列。
4. 使用[组合测试](strata/README.md) 分开记录冷启动、前填、首字、生成、请求墙钟、实际内容长度及资源。提前 EOS 仍保留原始结果。上下文配置、精确输入长度和召回质量独立验收。用 `--profile42 --route-hist` 诊断算子耗时和专家复用机会，测速时关闭。Q8_K 设备路径仍逐行执行。

仓库根目录运行 `bash tools/verify_public.sh`。公开版包括源代码、许可、测试及脱敏统计，外部 SDK、驱动、模型、现场控制器和机器配置需单独提供。

## WSD 专家权重复用

按[构建说明](../main41/native/README.main42.wsd.md)生成单独的 `libk2rt42-wsd.so`。用恢复版的 17 层配置，指定该库、新运行目录、`--context 4096` 和 `--reuse-prefix` 即为 E 组配置。每层保留上次成功执行的八个专家槽位，每命中一位省两次解码，仍等四次。专家权重复用与文本前缀复用相互独立。D 组使用相同前缀策略、上下文和本地页映射，仅使用原恢复库。

从 `examples/main42` 运行下列命令复建 D/E 的本地 Embedding 页映射。保留已有映射和原文件，两个实验的 `--cache-map` 均设为 `$STATE/local/map.txt`。行号只适用于清单绑定的模型。

```bash
python3 -c 'import json,sys; json.dump(list(range(110592,126976)),sys.stdout)' > "$STATE/ids.json"
python3 -IB graph/token-overlay.py --model "$MODEL" --base-map "$CACHE/map.txt" \
    --ids "$STATE/ids.json" --head-rows 16384 --max-mib 129 --output "$STATE/local"
```
