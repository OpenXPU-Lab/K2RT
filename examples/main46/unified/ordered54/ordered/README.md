# MOE54 有序 QSA 联合图增量

此增量基于 m43ord01，设备证据见 [独立回放](../measured/README.md)。联合图使用 30 层 GDN、40 层 HC/shared、17 层 IQ3_S 路由专家、Q6_K 词表头，QSA 保持原有上限 128 个选中位置、最多 8 个查询行。超过设备处理范围沿用原 CPU 回退。每个实际 QSA 面板的物理票据为 3 发 1 等。旧图日志中的逻辑等待数不能直接累加。原图、原生产服务和现场调度均未变更。

## 构建和交接

先按上层 README 生成 s54。图增量位于 graph，复建命令和依赖见该目录 README。原生增量仅适用于 m43ord01 的已验 125 项原始源清单。需另备原项目来源、匹配的 Native17 DSO 和 MOE53 三份已验镜像。公开包仅含文本增量，不能单独启动设备。

从包根运行

```bash
python3 -IB ordered/provider/ordered_overlay.py "$ORD01" native "$K52" s54 "$IMAGES" ordered-delta
bash ordered/provider/build_ordered.sh "$ORD01" ordered-delta ordered-build
python3 -B ordered/prompts/test_prompts.py
```

应输出 3 份 Native 源、3 份 loader 及更新清单。新清单 SHA256 为 b11b7ef31890ca87b57ce69a5d7cc9f96562e650ad27503c3e4ff7599d160461。合并时用独立目录，勿覆盖原包。保留原 plan、GDN、HC、QSA 及状态缓存实现。每域 MoE 工作区 109051904 B，不命中的域不增程序槽。首次命中时 PD0 42→45，PD1 40→43，各域上限 56。三镜像在该域只绑定一次，代码传输每方向 18240 B，独立于数据账。两个域都在首条请求命中，第二条未增加绑定。

提供可移植的构建与计账源码。站点专用启动器、锁、私有运行目录和实物镜像不随包公开。实测控制台验收见 ../measured。

## 两条诊断请求

原引擎 /completion 顺序收取 60 个重复正文词元和 46 个普通正文词元。单槽，4 线程，batch 与 ubatch 均为 64。禁用前缀复用，每条生成两个词元，包含一次真实解码。逐个核对普通文案的词表编码。分段允许实际前填拆图，要求其总行数等于提示长度且尾部有单行解码。保持资源采样、主线缓存开关和原故障检测。原始服务 HTTP 全链路延迟不在此诊断中。

按 verified.json 的 request_ledger 读取 startup、requests.stable64、requests.ordinary。每条分别核对完整日志字节边界及哈希、原始 Top8 ID、置换、各宽度分组、两域发射、物理等待、数据传输、冷绑、QSA 回退和状态复用。系数与激活在图内逐字检查，日志仅保留路由与置换。K52 逐票复算 CPU 准备区间与 GU 提交调用交集，不推断设备重叠。两次请求之间或之后出现无法归属的算子将拒收。零命中可据实记录。单条重复文案不代表通用负载。

controller/legacy-ord01.json 来自历史原图。仅在历史重放中将原票据缺少的 g32 归零，复核算子、传输、K52 和物理队列。原图没有新 K53 记录，不用于验证新候选路由、数值或速度。新候选仍为 OFFLINE / BUILD。
