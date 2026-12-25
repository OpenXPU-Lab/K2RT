# MAIN57 组合 ELF 的离线复建

设备构建另需本地提供可见性扫描源码。设置 `K2RT_VISIBLE57_SOURCE` 指向 SHA256 为 `3c17bc642d8a7fd37dd499c0016e2f7f62f08e5af8d03245020286e492e0ca06` 的原始文件。公开分支不含这一文件，构建在解包和编译前校验其摘要。缺少本地输入时，可从固定历史提交取得主机测试及对应夹具，在独立目录回放。

`build57.sh` 从已复制的公开 MAIN57 文件重建 Common、ggml-kunlun、Dense，并重建与 MAIN56d 相同的 libllama。MAIN56 的 `frameworks/ggml/kl1/build.sh` 保持原用途；这里复用它的 `compose.sh`、ABI 检查和当前正常的固定图像检查。所有源码变更应用到独立临时目录。

输入使用已验证的本地工具链，设置 `CC`、`CXX`、`XRE`、`XDNN`、`XTDK_DIR`。既有隔离构建为 Linux x86-64 Jammy，GCC 12.3.0，具有 Ninja、CMake、Git、Python、binutils 和 AVX2 相关编译选项。设备、网络、现场脚本和模型均不参与此构建。

| 实参 | 来源 |
| --- | --- |
| `K2RT` | 含原 MAIN56 与 MAIN57 公开清单的源码树 |
| `COMMON_TAR` | `kunlunK200_lib` 的 `1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40`，Git tar 前缀 `lib/` |
| `LLAMA_TAR` | `llama.cpp` 的 `f68cd9fffdbb8fa995ef0b912da33eeaafba004e`，Git tar 前缀 `llama/` |
| `FIXED_374` | 经[固定清单](../../../../tools/hpc/common/build-inputs/fixed.sha256)校验的 374 件历史构建输入。含三项 combine 修正，旧 M64 已隔离，严禁部署该目录 |
| `LEAD_FA_DIR` | 按固定历史复建配方双编核验的更正 FA `.bin` 和 `.entry` |
| `RUST_LIB` | 历史 `0de64c1a…` 的本地可验证 `libk2rt.so` |
| `NEW_DIR` | 独立、尚未存在的输出目录 |

```sh
git -C COMMON_SOURCE archive --prefix=lib/ --format=tar 1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40 > common.tar
git -C LLAMA_SOURCE archive --prefix=llama/ --format=tar f68cd9fffdbb8fa995ef0b912da33eeaafba004e > llama.tar
bash build57.sh K2RT common.tar llama.tar FIXED_374 LEAD_FA_DIR libk2rt.so NEW_DIR
```

入口运行公共 Common 双编，并从本次生成的第一个安装前缀复用头和 CMake 定义，因此不需要旧版 Common/56d 二进制包。仅在该前缀把经原 M64 守卫校验的已修 FA 放入 374 件固定集；新 KV CL 仍单独构建并验摘要。之后按原 MAIN56 渲染代码、应用 FFN57 和 PP57 叠加、双编 Dense、编译并重编目标前端，验证 ABI、依赖和四个 ELF 摘要。构建后看 `NEW_DIR/artifacts/SHA256SUMS`，其中仅列四件构建产物。日志另输出临时工作目录路径，便于审阅失败样本；容器退出时 tmpfs 会移除。

两条 `-fmacro-prefix-map` 维持原 56d llama 和组合 ggml 各自的诊断文件名前缀。它们是已冻结的编译输入。目录本身无需存在。出现摘要差异时，从实际渲染源、导出及重定位开始定位，再与原冻结构建的 RODATA/代码节核对，不能用增删输出哈希掩盖差异。编译产物和模拟通过不构成设备准入。
