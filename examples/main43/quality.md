# MAIN43 quality and prefix checks / 质量和前缀复核

The original MAIN43 C ladder keeps its four failed format checks in [results.json](results.json). Each of those requests had a 32-token budget. The two different questions on a shared document cannot establish parity for the same question by themselves.

A separate native loopback probe used the archived MAIN42 D ladder tokens. It evaluated question B with a clean slot, primed the slot with question A with reuse off, and repeated the **same** B with reuse on. Sampling was greedy, capped at 64 tokens for B and one for A. The [record](prefix.json) contains SHA-256 of each JSON-serialized token list using Python default spacing. A cold slot here means no KV reuse. File pages may still be warm.

| Prompt length | Common A/B prefix | Actual reuse | Cold/warm prefill (s) | Matching generated IDs | Ordered answer | Exact words |
|---:|---:|---:|---:|---:|---|---|
| 128 | 115 | 96 | 12.930 / 2.698 | 7/7 | yes | no |
| 512 | 498 | 480 | 40.952 / 2.808 | 32/32 | yes | no |
| 2048 | 2033 | 2016 | 164.461 / 2.973 | 64/64 | no | no |

The 2048 runs hit the output limit. A separate retry on the identical B prompt used 2,044 cached tokens and a 128-token output cap. Its first 64 IDs matched both previous runs. The model finished at 81 tokens and supplied both requested words in order, with additional text. Exact format still failed. No evidence of a cache-induced token divergence was observed on these pairs. These checks do not establish general cache equivalence, long-context accuracy or behavior at 8K and 16K.

To repeat a pair, use the saved ladder suite plan with both rendered ID lists, a fresh evidence directory and an idle exclusive single-slot engine. Use the native loopback port. Keep raw prompt and response data private. Repeat for each length with a new output path.

```sh
python3 -IB examples/main43/prefix_probe.py "$LADDER_PLAN" "$FRESH_DIR" 2048 --port 23062
```

## 中文复核说明

原验收每次最多生成 32 个 token，四项严格格式失败均保留。另取原始输入 ID，在同一槽位先清空运行 B，清空运行 A，再让 B 复用 A 的前缀。三个长度的 B 冷热结果逐 token 相同。2048 档两次都在 64 个输出 token 时截断。追加同题把上限放宽至 128 后，模型生成到第 81 个 token 自然结束，按顺序找到了两个词，仍附带解释。该实验区分了截断与格式问题。它只覆盖表中三对原题。常驻 API 继续默认关闭前缀复用。

## Multi-row boundary / 多行边界

The host grouping reference preserves the eight route positions in each row. Five captured rows from layer 7 gave two groups of four for experts 118 and 59 and 32 single-row tails per projection. All 153,600 intermediate and final FP32 words matched the ordered single-row reference. The [gather reference](native/src/gather.h) converts validated row codes to the four active lanes of each 32-lane K32 tile. For Down, pass 128 valid bytes of AR from each physical 256-byte slot. Four projections matched all eight independent X/AR hashes. This is offline validation. Device-side gather, owner integration and physical four-row execution still need acceptance.

当前实机前填仍逐行。离线五行样本按同一专家分组，每种投影形成两组四行和 32 个单行尾项。Down 的 AR 槽位步长为 256 字节，仅有 128 字节有效。四次真实投影聚集后的 X 和 AR 共八份摘要与独立参考一致。此处不发布多行设备速度。
