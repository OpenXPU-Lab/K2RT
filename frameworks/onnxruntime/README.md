# ONNX Runtime 双投影适配

`quant.c` 通过 ONNX Runtime 的自定义算子接口注册 `org.openxpu.k2rt::QuantProjection` 版本 1。CPUExecutionProvider 负责调用该算子，两个整数投影、缩放、舍入和饱和交给 K2RT。示例模型把已训练的权重和右移量作为 ONNX initializer，输入为单个 64 像素样本，另由 ORT 标准 Slice 和 ArgMax 节点从 32 个 int32 输出中选择前 10 类的预测值。该模块没有自动分区器或通用 Execution Provider。

每个 ORT 会话从节点属性 `hal` 选择 Native 0 或 IREE HAL 1。同一共享库实例的多个会话共享不可变的算子域。域存活到库卸载，调用方须先释放会话。测试覆盖两个会话同时存活、依次执行、释放其中任意一个后继续使用另一个。底层固定图一次接纳一个请求，未承诺并发执行。所有输入保留在 CPU 上，K2RT 在每次调用中上传、执行、取回并审计结果。

## 复建

从项目根目录运行。使用 ONNX Runtime 1.23.2 的 [C API 头文件](https://github.com/microsoft/onnxruntime/tree/v1.23.2/include/onnxruntime/core/session)，以及同一次构建的 libk2rt.so 与 libk2rt-kl1.so。build.sh 会核验两个头文件的摘要，不会下载或复制上游 SDK。

```sh
bash frameworks/onnxruntime/build.sh "$ORT_HEADER_DIR" "$K2RT_LIBDIR" "$OUT"
bash frameworks/onnxruntime/host.sh "$K2RT_LIBDIR" "$XRE_INCLUDE_DIR" "$OUT"
```

第二步需要 Python 3.10、ONNX 1.19.1、ONNX Runtime 1.23.2、NumPy、Clang 和已生成的 qimages.h。使用新的输出目录。测试脚本在临时文件夹构建 SDK 替身，核对动态链接和进程映射，再运行两条路径。8 个测试样本分别逐字核对两个会话，共得到 16 组结果。接着交替释放并重建会话，另核对 2 组。错误用例包括无效路由、右移量、形状和底层首次设参失败。用例核对模型本来的预测，保留模型分类错误。

设备验证另用 `check.py one LIBK2RT_ORT_SO FIXTURE_ROOT NEW_OUT`，只读取 [digits](../../examples/digits/README.md) 的 training.json 和 test-0000。每条路径调用一次，预计共 4 次 KL1 发射。NEW_OUT 必须不存在。输出包括两份序列化 ONNX 模型、两个小端 int32 结果及 results.json。与宿主对照隔离，设备窗口不得装载测试用 SDK。计时覆盖整个 ORT session.run，包括主机图节点和同步设备往返。
