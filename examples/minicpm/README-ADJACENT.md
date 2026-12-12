# MiniCPM 相邻 MLP、RMS 和 QKV 的诊断采集

`prepare_adjacent.py RELEASE_ARCHIVE NEW_OVERLAY` 从 2026-12-01 的发布证据归档提取两份固定 SHA 的模块，生成带插桩的独立副本和 `overlay.json`。从 K2RT 根目录使用 `bash examples/minicpm/build_capture.sh NEW_BUILD adjacent` 编译诊断 ABI 透传库。此命令只构建本地采集入口。未来获准采集时，将三份 overlay Python 文件放入该精确发布的私有工作副本包目录 `vllm_k200_offload`，使用实际 provider 和诊断库，设置 `K2RT_CAPTURE_ADJACENT=1` 及原捕获工具的 `K2RT_CAPTURE_DIR`。收集真实 worker PID、完整 ABI trace 和其 SHA。采集改变时序，不能用于计时验收。

仅观测模型直接循环中的第 0 层 MLP 到第 1 层输入 RMS。调用原生 CPU fused-add-RMS 前检查最后一条成功的 ABI 事件确实是同阶段、同 M 的 G(4,5)，并校验现场 MLP 输出 SHA。实际调用前后保留原始残差字，直接记录传给原生调用的 gamma 和 FP32 epsilon。观测异常不会导致 native 算子重跑。诊断库额外保留 W6 和紧邻成功 G(4,5) 的 F6 投影输入输出。每阶段 M=1、8 各保存第一份匹配样本。

用 `python -BS examples/minicpm/verify_adjacent.py CAPTURE_ROOT/adjacent-PHASE-mROWS --worker-pid PID --events-sha256 DIGEST` 离线核对全套输入。校验同一 ABI 运行、进程、阶段、相邻事件、形状、原始输入和权重身份。验证通过后给出驻留图各输入和参考输出在私有捕获根下的相对路径。W4/W5/W6 和 absmax 交 `tensor/xdnn/w8_resident/pack.hpp` 整理后再绑定租约，FFN、residual、normalized 和 QKV 分别比较。历史 trace 无法补齐同批的残差或参数。

本轮离线复核使用历史真实 MiniCPM O projection 到 post-attention RMS 的一行原件，原始 residual 与 normalized 各 2,048 字逐位相等。该边界与新观察的 MLP 到下一层 QKV 有别。后者的采集交接与跨批错配使用合成 ABI 事件测试 M=1、8。当前没有目标边界的同批新抓取或真实设备验证。
