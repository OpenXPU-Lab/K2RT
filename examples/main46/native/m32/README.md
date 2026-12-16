# MOE53 同专家 M32 动态前填增量

本目录提供运行图改动及离线回放。依赖 K2RT 的 MAIN45、MAIN46、MOE51 和 MOE52 公开源码。设备投影的独立构建和许可见本次交付的 open-src。这里的预填结果仅为 CPU 实图及离线调度复算。不要把精度窗两次投影相加当作整图单步。

## 构建

在 Linux 使用 Python 3、G++ 11、Bash。ROOT、M51、M52 指向现有 K2RT 仓库、MOE51 和 MOE52 源包根，OUT 是新建空目录，目录变量均使用绝对路径。

```bash
sha256sum -c sources.sha256
bash order.sh
python3 -IB "$M51/resident/stage.py" "$ROOT" "$M51/dispatch" "$OUT/m51"
python3 -IB "$M52/stage.py" "$OUT/m51" "$OUT/m52"
bash test.sh "$ROOT" "$OUT/m52" "$OUT/mock"
# 提供已验 Native17 库时，同时对串行和交叠两臂分别双编
bash test.sh "$ROOT" "$OUT/m52" "$OUT/linked" "$NATIVE17_SO"
```

test.sh 使用 stage.py 生成五份源。保留 MAIN45 其余原件和既有 M4/M8/M16 绑定。每个 PD 追加 mac32.bin、fold32.bin、append32.bin，对应独立加载清单中的 mac32、fold32、append。沿用旧 scatter 和首条 gather。启用 K2RT_MOE44_GU=1、K2RT52_OVERLAP=1、K2RT52_TRACE=0。借用会话入口 k2rt46_top8_rows_v1 不变。内部 ABI 3 的 k2rt_moe53_run 使用 19 项句柄，禁止复用旧短表。

在既有 MAIN45 图变换之后对新的 llama.cpp 源码树执行 `python3 -IB wide_apply.py LLAMA_TREE`。输入头文件以摘要固定，脚本同时生成 regroup53.h，无需改动模型定义。MAIN46 widea 形态使用两个域共 21 个业务池、每域 21 个程序和 208 MiB 工作区，Q6 输出头保持原路，HC 和 GDN 留在 CPU。该诊断每次多行回调上限为 64。超界报错，调用者必须约束批和微批。不要直接替换其它联合图的计数模块。

## 单请求验证

使用英文正文 `(" The sky is blue." * 12).lstrip()`，203 字节，无换行。原始 60 个词元在 prompt-token-ids.txt。以 MAIN39 上游 CPU 原图、原始 GGUF、四线程、单请求执行，batch 和 ubatch 均 64。关闭前缀复用，直接使用词元数组，不套聊天模板，贪心生成上限为 1。该正文是重复负载诊断，不能外推一般预填。

- 原 CPU 输出词元 561。route-evidence.json 按真实原序路由，L7/E23、L7/E141 和 L21/E67 在零起点 16 到 47 全命中。L39 只算最终一行。CPU 参考共 961 行。
- 先检查每个回调内原调度能否在 16 的倍数位置保留连续 32 行命中。有则整次顺序不动。否则取出现次数最高且至少 32 行的专家，同频取较小 ID，按原相对次序聚集前 32 行。剩余行顺序保留。X、ID 和原系数整行同置换，逐字核验。设备成功且所有输出有限后，按原行地址写回。无跨层、跨回调、改路由或重算系数。
- cpu-plan.json 在同份原始路由上得出 3→17 组，路由部分 25,016→23,272 发，252→196 等，不含服务启动与 Q6。row-check.log 为原 CPU Down 输出乘原系数并顺序求和的独立核对，583 行换位，1,968,128 个输出字与原图、原行序均无差异。私有原始张量不随包发布。
- order.sh 验证 1–64 行、逆排列、负控与合成账本，合成记录只用于软件测试。wide_account.py 逐图核对物理发射、传输和结束报告。audit.py 读取本次单请求原始服务日志，分隔监听前的启动请求，逐回调复算实际行置换与 M32。跨回调的相同专家不得合并。raw_completion.py 和 compare.py 供已验证的同机试验执行器使用，不放入热路径。
