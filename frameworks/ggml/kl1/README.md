# GGML 接入 K2RT KL1

本目录包含应用于 [kunlunK200_llama.cpp f68cd9ff](https://github.com/UnagiDojyou/kunlunK200_llama.cpp/tree/f68cd9fffdbb8fa995ef0b912da33eeaafba004e) 的增量，Common 使用 [kunlunK200_lib 1fbe0d8c](https://github.com/UnagiDojyou/kunlunK200_lib/tree/1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40)。保留 [GGML 许可](project/LICENSE.llama)、[Common 许可](../../../runtime/dense_q4/group56/public/LICENSE.kunlun) 与上游贡献记录。K2RT 公开部分不分发原厂工具链、模型、库和设备镜像。

## 只读复建

默认使用原始执行分支。构建脚本直接使用本目录的 queue 和 runtime/dense_q4/images.py 的 374 文件清单。queue 的两份源码保留原 MIT 许可，来自仓库历史的 RMS 融合队列。在已有合规 Common 前缀上复建桥时无需加载历史实验目录。

如需单独核验受管单投影，在 compose.sh 或 build.sh 末尾添加 `--managed`。先校验全部 17 个父文件，再给生成树应用 model/managed.patch 并校验三个新文件和 provider 头。该选项需要 C++17。保留原 PD0 线程、锁、工作区、根和退场检查。只有已附令牌的普通投影借用模型对象，直接引用及准备好的激活、组执行保持原分支。投影错误立即终止。此配置尚需独立链接和设备对照。

原图成功和释放记录通过后，使用 model/projection.py 中的 `reconcile(lines, expected_m1=..., expected_pp=...)` 复核单个 owner 的普通投影。预期值只含计划中走令牌的普通投影。K2RT_PROJECT 单列原路径调用和权重表示标志并集。设备发射次数、内核选择及耗时仍需分别取证。运行 `python -IB frameworks/ggml/kl1/model/projection.py` 检查合成记录与拒绝用例。

从仓库根运行 `bash frameworks/ggml/kl1/compose.sh "$FRONT" "$NEW"`。FRONT 是含指定提交的上游 Git 仓库或脚本固定 SHA 的源归档。脚本在新目录渲染原队列补丁、投影、暂存根、权重对象以及 GROUP56，并检查 [17 份生成文件](rendered.sha256)。不会修改上游仓库。独立的 profile 目录用于诊断原始物理分块，本组合使用 project。

## 现有 Common 前缀构建

用[模型前端](../model/STANDARD.md#guarded-ggml-and-the-projection-bridge)的同一份 f68 头文件、已核 DUO56 前缀、兼容 Rust 库和原许可 SDK。以下命令接受已修正的 374 件，`FRONT` 必须为含目标提交的 Git 仓库或指定源归档，不能直接替换为已解包目录。`BUILD` 和 `CLIENT` 为两个尚不存在的目录。`ACCEPT` 是主控提供的进程准入头。

```sh
export XRE XDNN JOBS=1
bash frameworks/ggml/kl1/build.sh "$FRONT" "$PREFIX" "$RUST_SO" "$BUILD"
bash frameworks/ggml/model/build-standard.sh guarded "$BUILD/llama" \
    "$BUILD/build/bin" "$CLIENT" "$ACCEPT"
```

此处 `$BUILD/llama` 是生成后的源码树。K2RT 库和桥接库须同源配套。运行时保留 `$BUILD/native`、`$BUILD/build/bin`、`$PREFIX/lib`、`$XDNN/so` 和 `$XRE/lib64` 的同一套依赖，并以实际映射核实。勿与 384 件 Stack 库混装。历史重建、诊断补丁和固定组合各有自己的验收条件。

`build.sh` 验证完整修复后的 374 文件集合、双编 Dense、C11 协商、依赖闭合与重复链接。匹配研究环境下，在两个独立目录重新生成的三个文件均与实机用件逐字相同。设备计数和质量回归仍须独立执行。

| 文件 | 研究版本 SHA-256 |
|---|---|
| libggml-kunlun.so.0 | `650f071cefdb4aa94977882dd56f460e82d7c4209105321da3ef917aac923b14` |
| libk2rt_dense_q4.so | `9c5a50fd4a91f3af50ac4ac9d3cda7e7bd38d13d38f45e22003ee2a1403e26d9` |
| libllama.so.0 | `56a6bb63a2808d707ca0fd4cbe1765d10c89e60f5c809827bf9b03be2d93cf43` |
| libkunlunk200.so.0 | `edf77ff1b4c27b52abaa3c99b03ea1057f64e6dbbc29c2cf5f263afc71c949e6` |
| libk2rt.so | `0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f` |

## 运行边界

仅支持独立核验身份和空闲状态后的 K200 PD0 研究窗口。启动前确认实际加载的 SONAME、设备程序清单、硬件隔离表、同一进程同一 Common 实例及排他租约。固定 V7、W8_PP、F32，关闭 PP_FAST、M1_FAST、旧自动放置和诊断插桩。原路径用独立进程和私有前缀保留。每个窗口保存完整的三域进入及退出记录。

* 以 `K2RT_KL1_GRAPH=1` 和 `K2RT_KL1_PCI` 绑定当前实测设备标识，保留 `GGML_KUNLUN_Q4_ACT_SHARE=1`。由经过容量核查的 `K2RT_KL1_SCRATCH_MIB` 限定 Rust 暂存池，`K2RT_KL1_MODEL_WEIGHTS=1` 将 Q4 对象的挂接、上传与回收交给 Dense。底层模型大块由上层提供。
* 保持其他条件一致，单独切换 `K2RT_KL1_GROUP=0`、`capture`、`duo`。检查组日志、[根及代次证明](../../../runtime/dense_q4/group56/roots56/public/)、[权重收据](model/receipt.py) 和 [暂存收据](scratch/receipt.py)，随后核对物理发射增量与完整 logits。记录没有命中的原因。禁止靠移动有依赖的节点或跨越 RoPE 强造相邻投影。
* 有歧义的设备退场、未完成的等待或护栏变化均停止后续发射。研究窗口内没有发布入口。回退时在确认无在途任务后退出隔离进程并使用原安装及环境。参见 实测结果与限制。

## 历史 Common 生成配方

以下仅供追溯 56 版早期实物，单独保留离线工具和旧源码钉。上述生产客户端不执行此过程。历史输入不得直接装载或用于正式运行。

完整编译另需已获许可的 XTDK、XRE、XDNN、配套 C/C++17 编译器、CMake、Ninja 和带原生内存池的 K2RT Rust 共享库。工具链来源与版本见 MAIN54。各输入使用绝对路径。LIB 是固定 Common 的干净源码目录。FIXED54 是仅用于离线复建的 374 文件历史输入，含三处长行修复，**其中原短前填 FA 已隔离，严禁部署这一历史目录**。FA55 是按 修订时间表 双编核验的新核及入口。PREFIX 是专用于本次构建、保留原安装 CMake 元数据和其余头文件的全新隔离安装前缀。预先排除旧 kernels 目录及旧 Common 动态库。OUT 和 BUILD 均不得存在。

```sh
set -eu
: "${XTDK_DIR:?}" "${XRE:?}" "${XDNN:?}" "${PREFIX:?}"
mkdir "$OUT"
bash runtime/dense_q4/group56/duo/public/build-lib.sh \
    "$LIB" "$FIXED54" "$PWD/tools/hpc/common/build-inputs" "$PWD/tools/hpc/common/build-inputs" "$OUT"
test ! -e "$PREFIX/lib/kunlunk200/kernels"
mkdir -p "$PREFIX/lib/kunlunk200"
python3 -IB tools/hpc/common/build-inputs/stage-m64.py "$FIXED54" "$FA55" "$PREFIX/lib/kunlunk200/kernels"
python3 -IB frameworks/ggml/kl1/check_images.py "$PREFIX/lib/kunlunk200/kernels"
install -m 0644 "$OUT/a/k200.h" "$PREFIX/include/kunlun/k200.h"
install -m 0755 "$OUT/a/libkunlunk200.so" "$PREFIX/lib/libkunlunk200.so.0.7.22"
ln -s libkunlunk200.so.0.7.22 "$PREFIX/lib/libkunlunk200.so.0"
ln -s libkunlunk200.so.0 "$PREFIX/lib/libkunlunk200.so"
bash frameworks/ggml/kl1/build.sh "$FRONT" "$PREFIX" "$RUST_SO" "$BUILD"
```
