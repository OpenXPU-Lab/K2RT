# MAIN45 Dense 设备候选

[English](README.md)

四个候选均借用 MAIN41 Native17 owner，按各自固定形状、数值合同和镜像清单使用。单投影同窗热中位对比仍保留 CPU 默认路由。生产图需独立验证接线。

- [Dense08](w13ew/dense08/README.md) 是 K2048×N12288 的 Q4_K W13 融合 EW。
- [Dense09](w8stream/dense09/README.md) 是四项全尺寸 Q8_0 流式 W8 投影，展开的 AS 为 FP16。
- [Dense10](w13q5/dense10/README.md) 包含 QKVZ 和 Out 两种 Q5_K W13/K4 规格。
- [Dense11](out46/dense11/README.md) 包含 K4096×N2048 的 Q4_K 和 Q6_K GDN Out，两种数值合同分别验收。

运行 `CXX=g++-11 bash test.sh "$K2RT_ROOT"` 可复验四套宿主接口和加载代码。设备镜像按 [英文步骤](README.md#linux-build) 双冷构建。W13 复用社区原 17 参镜像，使用 KL1 包内 ARM 编译器；Q6 复用 MAIN45 两个原镜像，使用原生 x86 XTDK。安装前按各清单核对 ELF、原始代码和补零装载身份。

W13 EW 和 W8 stream 在借用会话内完成单次等待。Q5_K 与 Out46 的调用方先在同域等待，再调用 complete 发布 Y。交付包含源码、开放许可与脱敏账本，SDK、运行库、模型和镜像由使用方提供。
