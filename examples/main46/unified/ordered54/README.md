# Joint54 — MAIN46 按需 M32

最新 m43ord01 有序联合图见 [ordered/README.md](ordered/README.md)。在解压根目录运行 bash test.sh，额外传入 MOE53 图源码绝对路径可运行 C++17 重排测试。

有序版本已在两次真实模型请求中触发 M32。见 [设备回放与限制](measured/README.md)。这里单独保留较早的离线基线供重建。现场部署工具不随包发布。

## 接入边界

- 保留 k2rt46_top8_rows_v1、单行分支、17 层 IQ3_S WSD、原始路由系数、Q8_K、Fold43E、H/Q 检查及四阶段等待。原始图限制每次回调 1–4096 行。联合图、原生库、三份已验 MOE53 镜像和计账器必须配套切换。只对单个回调内的同一专家聚集。64 行为稳定排序块，调度仍在整次回调中连续寻找 16/32 行票，支持跨块自然命中。保留末行单行处理。对不上标签或资源时拒绝本次运行。
- joint 下游 GDN、HC、Q6 和缓存不作改动。叠加器只改原生三源、增加三份镜像，原 27 个池和地址不变。图端与原生成对升级，图输出恢复原行后再交给后续节点。部署需以原生产控制器独占、健康和退场规则为准。本文不授予上机权限。
- 每 PD 仍使用 109,051,904 B（104 MiB）MoE 工作区。没有 M32 时保持原 16 行布局，行尾 53,452,288 B，加 32 组最坏界至 108,035,584 B。命中时前 16 行沿用原槽，额外行的标量 P 每投影只留一个专家大小。第 32 行尾 62,664,192 B。4/8/16/32 每宽各一组完整 scratch，界为 87,348,992 B。内存按各票互斥复用，不能同时提交两张票。K52 后台线程只读准备下一票。标量须先 MAC 再 Fold，分组须先 gather、append、MAC、Fold、scatter 全部提交，方可复用同宽组临时区。依赖同一 PD、同一 FIFO 串行完成，不可照搬给多流。公开独立算子继续要求调用方各缓冲区不重叠。
- 三份镜像在初始化时校验并保留一份宿主字节。各 PD 第一次满足 M32 的回调在 owner 空闲时注册，累计新增 3 个程序槽，代码 H2D、D2H 各 18,240 B，计时单列 K54 bind，已含于回调墙钟，不能重复相加。命中后注册保留至会话退出。无命中域不增程序或数据分配，主机票据及镜像缓存仍有开销。物理 HBM 需重新采样。若注册失败、句柄重复、传输或计数异常则关闭该会话，不重发。原 K52 单票发射为 36R − 8G4 − 20G8 − 44G16 − 92G32，仍为 4 等。原始队列、缓存、H 域和读回门保留。

## 源码复建

使用前版公开 MOE51、MOE52、MOE53 图和内核增量。K52 是 MOE52 stage 输出，G53 是公开 MOE53 图源码，E 是解压后的配对证据目录。JOINT 为组装好的原始 MAIN46 joint 源，IMAGES 是经 MOE53 原始构建验证的三份 loader 所在目录。全部输出目录须新建。公开件不含 SDK、模型或已编译二进制。

```bash
sha256sum -c SHA256SUMS
python3 -IB "$E/verify.py" "$E/records.json"
python3 -IB "$E/negative.py"
bash graph/test.sh "$G53"
python3 -B account/test_account.py
bash native/test.sh "$ROOT" "$K52" "$G53" "$E/records.json" mock-out
python3 -IB "$G53/stage.py" "$K52" s53
python3 -IB native/stage54.py s53 s54
python3 -IB native/apply54.py "$JOINT" "$K52" s54 "$IMAGES" delta
bash native/build_joint.sh "$JOINT" delta build-out
```

图接线见 graph/README.md。重新生成同一基线的联合监控脚本用 python3 -IB account/controller.py ORIGINAL_HARNESS NEW_DIR。将输出 live_joint.py 与 joint_account.py 同时用于运行时和 summary_joint 汇总，保留 GDN_CACHE_UPLOAD 开关，启动统计与请求分项分别汇报。兼容旧账仅限历史重放。在 HC 或 QSA 扩展站点必须保留各自附加的绑定、状态和计账检查，先在对应版本上重生成并复编，禁止用普通 joint 二进制覆盖。build_joint.sh 只针对原 joint 依赖集合。

## 验证范围

- 原单请求 32 次多行回调共 960 行的原始专家 ID 及置换、分批分组直接来自公开证据。单行 L39 不计入多行回放。命令级模拟固定数值输入验证各原始路由，恢复顺序测试另核系数和行关联。模拟激活与合成系数不能代替真实模型输出。
- 断网构建通过串行、交叠及延迟注入，检查地址孔径、两域、尾行、零命中、重复命中、坏路由、H、Q8_K、挂起、绑定中断、计数错和别名负控。图计数测试覆盖 4096 行。主机交叠不证明设备并行或吞吐收益。
- 新实机验收要同时核首命中与同域后续复用、未命中域零注册、逐域槽位和峰值、完整输出及退场。对照应固定联合图版本、算子、权重、提示、线程、冷热和缓存设置。没有速度达标线。原 MOE53 单提示仅供诊断。
