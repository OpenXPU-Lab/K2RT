# 标准 ONNX INT4 整数投影

从项目根目录编译共享的低比特解码器，再静态转换标准 ONNX opset 21 的双投影网络。

```sh
cc -std=c11 -O2 -fPIC -shared -Iinclude tensor/int4/int4.c -o libk2rt-int4.so
python frameworks/onnxruntime/int4/partition.py classification.onnx ./libk2rt-int4.so native lowered.onnx
```

转换器沿数据依赖识别 INT4/UINT4 DequantizeLinear、整数常量尺度、转置、两次 MatMulInteger、已核对的移位舍入与裁剪。形状和运算次序见 [模型与独立参考](verify_model.py)。不支持的图给出错误。产物只含一个 QuantProjection 计算节点，使用已有[原生/HAL 适配库](../README.md)。原始第一层权重有 2,048 个压缩字节；展开的 4,096 字节与原训练权重逐元素相同。实际传给 KL1 的是 INT8；此路径尚无设备端压缩权重带宽收益。

共用 [int4.h](../../../tensor/int4/int4.h) 支持低半字节优先、按行分组、整数尺度和显式零点。输出须能逐项无损表示为 INT8。分区器本次接入每张量的标量参数，其他分组合同直接用 C API 测试。

## 边界复核

分区器只接收推理用 IR 10、标准域 opset 21、一个 INT8 [1,64] 输入和一个 INT32 [1,32] 输出。所有张量常量均须内嵌且实际使用，不能覆盖图输入。INT4 或 UINT4 的单个零点只使用一个字节的低四位，高四位须清零。第一层权重为 64×64，第二层为 32×64。禁止外部数据、分段、训练图、局部函数和重载。完整 ONNX 形状推断还检查中间值声明。支持的程序范围比 ONNX 一般格式更窄。

对已有标准模型和新编的展开库执行以下测试。它包含有符号与无符号非零零点的完整权重对照、两条路由及输入、权重、尺度和算术变异负控。

```sh
python3 -B frameworks/onnxruntime/int4/check_contract.py standard.onnx ./libk2rt-int4.so
cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
   -Iinclude tensor/int4/int4.c tensor/int4/test_unpack.c -o /tmp/test-i4
/tmp/test-i4
```
