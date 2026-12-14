# 用 K200 从 GGUF 生成文本

这是单物理域的迁移入口。模型加载、分词、KV、RoPE、归一化、注意力与解码循环沿用社区 llama.cpp。K2RT 的宿主适配层接入原调度器和矩阵实现，检查权重、形状、执行位置和 KV 写入路径。设备内存和流继续由社区库管理，不会重复上传第二套权重。当前没有通过 Rust Runtime 全面接管资源或完全设备执行的验收。

## 准备

在 Linux x86-64 准备好兼容的 K200 驱动、GCC 12、CMake、Ninja、Git、Python 3.10+，按[上游安装说明](https://github.com/UnagiDojyou/kunlunK200_lib/tree/6c71021078922324176dfb38540399474d442a65)准备外部 SDK。设置 XRE、XDNN、XTDK_DIR，分别使用 4.33、20220919 和 2.7.98.2。XRE 根目录需有 include 和 lib64。如官方包只有 so，可在个人构建目录创建独立视图，include 与 lib64 分别链接到原 include 和 so。请保留 SDK 原件。

按[英文构建步骤](README.md#build-from-pinned-sources)从 K2RT 根目录编译两套程序。脚本锁定来源和 130 组镜像及入口，不随上游分支漂移。模型需自行按许可获取，两个已验文件及 SHA 见[同页](README.md#generate-text)。

## 运行

在获得独占使用权且确认两域健康后，设置实际模型路径与外部确认的 SHA。以下命令在 PD0 上执行。每次指定新的输出目录。

```bash
prefix="$PWD/integrated/prefix"
export LD_LIBRARY_PATH="$prefix/lib:$XRE/lib64:$XDNN/so"
python3 -IB examples/gguf38/smoke.py \
  --smoke "$prefix/bin/kunlun-llm-smoke" --bridge route \
  --model "$model" --model-sha256 "$sha" --pd 0 --mode mixed \
  --prompt "The capital of France is" --positions 16 \
  --strict-q4 --q6 k200 --save-logits --output run-01
```

标准输出是贪心续文。自定义 UTF-8 提示可使用 `--prompt-file`，脚本不会自动套用聊天模板。输出目录有 result.json、输入 ID、文本、运行日志和可选词表原件。正常生成与诊断分别记录。已知两个模型的词表头均为 Q6_K。设备写入核验失败、Q4 落到未声明路径或调度与发射记录不符时拒绝本次结果。位置检查包含模型计算图，宿主仍准备掩码、读写索引和采样。

切换原版时将 prefix 换成 original/prefix，同步更新库搜索路径并使用 `--bridge off`。CPU 对照使用原版和 `--mode cpu --bridge off`，去掉 `--strict-q4 --q6 k200`。相同历史下比较完整 logits，禁止将自然生成分叉后的位置当成相同输入。
