# MAIN45 — 双域 Q6 词表、HC_POST 与 Fold43E

[English](README.md) · [MAIN43 基线](../main43/README.zh-CN.md) · [请求账本](requests.csv) · [运行账本](paired.csv) · [候选算子与实机账本](operators/README.md)

本例交付 MAIN44 在指定 Qwen4-35B-A3B GSQ-RCO IQ3_XXS 核心及配套 PLE 上验证的组合。Linux 图保留原有 17 个 IQ3_S 驻留层，其余算子沿用 CPU 路由。原公开示例的默认行为不变。部署所需 SDK、运行库、模型、凭据和生成镜像均另行提供。

- Q6_K 输出头在两个 PD 沿 N 分片。每域接收相同的 K2048 激活并计算 N124160，按原词表顺序回传。仅无训练、无 LoRA 且单输出行时进入回调。已选回调遇到尺寸、完整性或 owner 状态异常即退出。
- GCC 11 / AVX2 版 HC_POST 加速连续 F32 identity-mix，保留先乘后加的两次舍入。其它输入使用原实现。
- Fold43E 只替换驻留 Gate/Up 的修正，Down、精度合同及四次等待保持原样。

## 复建和运行

按 [MAIN43 配置](../main43/README.zh-CN.md) 准备模型、PLE、XRE、MAIN41 assets 和 Strata。Native17 使用 17 参启动 ABI、aperture probe 和版本化符号。Q6 和 Fold43E 各用一套经过 SHA-256 固定的外部 SDK，具体身份见 [英文构建说明](README.md)。

```bash
example=examples/main45
python3 -IB examples/main43/native/plan43.py --out "$PLAN_ROOT" --main41-assets "$MAIN41_ASSETS"
bash "$example/build_images.sh" "$COMMUNITY_CHECKOUT" "$Q6_SDK" "$FOLD_SDK" "$Q6_OUT" "$FOLD_OUT"
bash "$example/build_provider.sh" "$PROVIDER_ROOT" "$PLAN_ROOT/assets" "$Q6_OUT" "$FOLD_OUT"
bash "$example/graph/build.sh" "$LLAMA_CHECKOUT" "$GRAPH_ROOT"
bash "$example/graph/test.sh" "$GRAPH_ROOT"
bash "$example/test.sh"
```

图构建先导出冻结版本，复放 MAIN42，核对词表修改的前后 SHA，再核对 HC_POST 补丁的原文件与结果。宿主检查可无 SDK、设备及模型执行。图 mock 核验 248320 个输出与四种失败模式。

正式开窗后校验本地核心模型身份，将其绝对路径写入 `$PROVIDER_ROOT/assets45/model.path` 第一行，按 [英文步骤](README.md#run-the-local-api) 用 `serve.sh` 启动。服务仅监听回环。退场核对双域、分配和 16 队列。保留原 MAIN43 整套以供切回。

五条确定性单请求中，MAIN43 对照 D 为 4.536 解码 tok/s、3.312 全请求 tok/s；组合为 5.272 与 3.739，采样序列全部相同。组合队列闭合 403304 发、45398 等；每域峰值 HBM 样本约增 304.375 MiB。独立完整词表测试 CPU 26.437 ms、双域 5.468 ms，设备按社区同序逐位一致，对原 GGML 相对 L2 为 2.392e-7。进程字段在不同分组重复记录。样本未覆盖随机采样与长上下文质量。社区源码附带 [MIT 声明](LICENSE.upstream)。

## MAIN45 整模型回归

[15 请求账本](regression.json)记录同一台 Linux K200 主机四线程的两次独立运行。15 个相同请求的全部贪心采样 ID 与 MAIN43 一致。两版在 128 和 512 上下文的四项严格检索均未通过。回归开启前缀复用，缓存温度可能不同。常驻服务关闭前缀复用。

中英文各 128、256 Token 连续生成，合计解码从 4.621 升至 5.451 tok/s。全部请求按总计数除以对应总时长，组合版实际计算的预填为 11.823 tok/s，首 Token 后解码 5.384 tok/s，含预填的完整请求为 3.449 tok/s。实测 36,343 行路由、983 次双域词表，1,312,280 次发射和 147,338 次等待均闭合。长上下文质量仍待解决。
