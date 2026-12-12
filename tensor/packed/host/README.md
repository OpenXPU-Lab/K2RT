# 固定 32 × 5120 压缩投影主机验收

仅用于 PD1 独占研究窗口。主机端读取同目录固定切片、输入、参考输出和镜像，逐个核对 SHA-256。测试使用真实 Bonsai 首 32 行和确定性合成 INT8 激活，INT4 是同一切片的无损转换。禁止将私有样本、转换权重或 mock DSO 纳入公共发布包。

在 Linux 源码根目录以隔离的空目录构建，构建脚本仅在替身 SDK 下运行程序。

```sh
bash tensor/packed/host/build.sh "$SDK" "$SCHED_RELEASE" "$PACKED_EVIDENCE" "$SAMPLE" "$OUT"
python3 -B tensor/packed/host/review.py "$OUT/release" "$PACKED_EVIDENCE" \
  "run,ptq,$OUT/mock/ptq-run" "run,i4,$OUT/mock/i4-run"
```

固定入口为 `k2rt-packed audit|run ptq|i4`。调用方负责新鲜身份、共享锁、独占窗口、按哈希装载、健康监控、硬件计数和恢复。每种格式必须先在 audit 模式核验全量上传与回读、一次函数创建及零提交，再经负责人核准独立单发。程序不自行授予设备权限。两种模式均使用独立的新工作目录，输出 `xre.csv`、`receipt.json`、`y.bin`。仅一次创建函数，代码指针是已核验的前护栏后 64 B 对齐视图。Rust 绑定并固定完整分配，SDK 参数设置使用校验过的三个内部视图。单发结束后再比对全部受保护字节。传输或等待失败时无法证明完成的资源保持固定，外层须按故障流程隔离。

`verify_packed.verify(directory, mode, kind)` 严格重建调用次序、地址、长度、释放和输出。文件本身不能证明设备来源。独立审查脚本按每组 128 项核对全部数位、符号、半精度尺度和浮点结果，再按本次地址做目标指令回放。使用真实窗口时，将上述两个 mock 路径替换为对应的证据目录。回放不测量性能。
