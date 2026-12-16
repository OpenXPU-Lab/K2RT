# MAIN46 多行 IQ3_S resident 增量

已在完整模型中验证分组前填，详见 [计数和时间](../model.json)。运行时使用统一布局库与双域批提交器。此目录的独立回归无需设备。

## 接入

同一 MAIN45 会话新增 [k2rt46_top8_rows_v1](rows46.h)。传入 session、layer、rows、ids、coeff、x、y，均为紧排行主序宿主数组。ids 为 int32[rows,8]，coeff 为 FP32[rows,8]，x、y 为 FP32[rows,2048]。调用方保证输入在返回前有效且不变，输出区独立。沿用开启 owner 的线程提交并顺序等待，成功返回 0；失败返回 -1，整批 Y 保持原状，关闭会话。调用方须为独立输出暂存预留每行 8192 B 宿主内存。单行接口 k2rt41_top8_v1 和双域词表头 k2rt44_head_v1 保持原用法。

只支持既有 17 层 resident IQ3_S WSD。每行 8 个专家 ID 互异且在 0–255，系数有限非负且各自不超过 1，和距 1 不大于 2⁻¹⁹。先验全批路由，然后按连续至多 8 行切分。小批内按原行和原槽扫描，同 ID 每四次出现组成一组，可跨非相邻行且槽号可不同，单行尾部沿用 W13、GU Fold43E、Down Fold11。组间不借用激活或工作区。四行组走 gather → MAC43 → FoldM4 → scatter。SwiGLU、Down 输入编码、加权归合顺序均保持。没有启用 Reduce45。

X/H 保留 MOE46 的 Q8_K 域检查，非零幅值字范围 0x2b800000–0x5f800000，零允许。过小值只在块峰值合法、码字可证明舍入至零时回收。对设备回读检查峰值码、量化码域、分组和、尺度符号和填充，修复块还检查原尺度位。无额外发等。X 在首次上传前修复，H 每个发生修复的行另传 16384 B。H 超界、Q 非法、状态或队列计数不合即拒绝，不自动重试。

## 资源与账本

工作区池 17 和 18 各为 58,720,256 B，较原 PD0 和 PD1 分别增加 52 和 30 MiB。读取原 WSD 和只读常量，不增加权重副本。各域在启动时多绑定 4 个程序，loader 共 22,272 B。实际 HBM 页占用由主线设备快照确认。

| 工作区半开区间，字节 | 用途 |
|---|---|
| [0, 3528448) | 原行 0，含四份只读常量 |
| [3528448, 26826240) | 余下 7 行独立端点 |
| [26826240, 54117888) | 16 组工作区，每组 1705728 B |
| [54117888, 58720256) | 未用 |

每个小批一行 `K46 batch layer=L pd=P rows=R groups=G launches=X waits=4 status=0` 后跟首行号、内层 ABI 纳秒、传输、修复及阶段数据。G 为各 ID 出现次数分别除以四向下取整后求和。四阶段发射依次为 R、17R−4G、R、17R−4G。成功共 36R−8G 发、4 等，H2D 为 8256R 加 H 修复字节，D2H 为 60736R。多行调用不生成旧 K41 layer 或 K42 wsd 行。K41 closed 的 pd0/pd1 计已完成行数。若后续小批失败，不能消费前面小批的结果。计时 ns 是小批内层调用时间，未覆盖整次图回调。

## 构建与核验

在本目录执行，所有输出目录必须为新目录。

```bash
python3 -IB stage.py "$K2RT_ROOT" new-stage
bash test.sh "$K2RT_ROOT"
bash build_images.sh "$K2RT_ROOT" "$SDK_TGZ" new-images
bash build.sh "$K2RT_ROOT" "$NATIVE17_SO" new-images/loaders new-build
```

复建时，stage.py 从 MAIN45 读取已核验的 resident、dispatch、plan 和 MoE 源码，生成新的源码目录。build.sh 输出 libk2rt46.so，运行时由原 owner 提供 Native17 及其依赖。输入镜像应为 MAIN45 已验证的原始或补齐 loader。加载器验证和补齐可用 `python3 -IB loaders.py RAW_OR_LOADER_DIR NEW_DIR` 独立执行。

四个镜像的实测身份对应 MOE46，原始和装载 SHA256 均见 [loaders.py](loaders.py)。W13 MIT 声明保留在 [MAIN45 声明](../../main45/operators/moe/W13-LICENSE)。

Linux 模拟使用真实 Session、绑定布局及两个调度路径。-O0 和 -O3 UBSan 检查 1/4/5/8/9/17 行、双域、16 组、单行尾、激活域修复和 9 项拒收。第二小批失败时整批宿主 Y 保持原样。四个程序已完成 XtDK 双构建验证，ELF、原始镜像和最终 loader 均与 MOE46 实测原件一致。模拟端的计数和耗时仅用于离线核验。
