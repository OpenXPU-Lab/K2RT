# Common 0.7.22 宿主源码复核

结论适用于装配入口 `279d11e`。**持有已核外部库和程序时可重建 Stack。仅凭仓内公开文件还不能从零生成全部 384 件。** 这里提供不依赖原私有脚本的 Common 宿主文本重放。它不执行编译、加载、设备调用或签发。

## 三个边界

| 范围 | 已核入口与依赖 | 验收限度 |
|---|---|---|
| 正式装配 | `tools/kl1/build.py` → [Dense](../../../runtime/dense_q4/build_stack.py) → [KV](../../../runtime/kv_cache/kl1/build.sh) 与 `frameworks/ggml/model/build.sh` | 从源码根读取 Rust、Dense、Flash、KV 及模型前端。外置 Common、384、XRE、XDNN、GGML 头和库。未发现生产装配调用历史样例脚本。 |
| Common 自身 | 上游 `UnagiDojyou/kunlunK200_lib` 提交 `1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40`，两份权重补丁，五项 [group56](../../../runtime/dense_q4/group56) 父变换和 [ROW58 宿主变换](row58.py.in) | 本工具核对 26 份源码和 MIT 声明。新构建仍需核实际 DSO、工具链、SDK 路径和装载结果。 |
| 设备程序 | [逐件记录](../../../runtime/dense_q4/images384.sha256) 与 [只读校验](../../../runtime/dense_q4/images.py) | 必须另备获准文件。历史工具只用于辨认来源。 |

现役构建对 Common 的两处绑定在 `runtime/kv_cache/kl1/build.sh` 和模型 `build.sh`。宿主双编归档中两份库均为 `5287d3c31d5f58e7513147d16af1549ac18edd056698b551b73d6e6e958554bd`，两份头均为 `14451915ca70805349dd18da069242d7524775e20ca61eac17a29adedb0dc39d`。查看 [Stack](../../../runtime/dense_q4/STACK.md) 的 SDK、SONAME 和四路实际解析门。指定验收头的两组历史包另有 `bundle.hook=7f049f4b…`。它来自 `--accept-header`，影响 CLI 及会话准入。缺少该外部头时不能复刻带门的同一 CLI 或沿用其资格。

## 独立重放

在独立临时目录中准备权重补丁结果。以下使用[正式构建输入](build-inputs/SHA256SUMS)中的 AUTO 和 EVO 原字节，也可给出同字节的外部文件。`K2RT`、`LIB`、`WORK` 均用绝对路径，`WORK` 为仓外新目录。保持上游源与工具只读。

```sh
set -eu
recipe="$K2RT/tools/hpc/common/build-inputs"
(cd "$recipe" && sha256sum --strict -c SHA256SUMS)
cd "$WORK"
mkdir src
sed 's/\r$//' "$LIB/src/q4-common.inc" > src/q4-common.inc
git apply "$recipe/hpc54-auto.patch"
git apply "$recipe/evo55.patch"
python3 -IB -X utf8 "$K2RT/tools/hpc/common/test_source.py"
python3 -IB -X utf8 "$K2RT/tools/hpc/common/stage.py" \
    "$LIB" src/q4-common.inc "$recipe/evo55.inc" rendered
```

原始 Q4 经两个补丁后应为 `f10a3217…`，EVO 表为 `c76b0df6…`。工具直接读取这两份数据，不执行外部 Python。只运行已核脚本，按 capture、duo、queue、KV 可见集、whole、ROW 顺序派生。原 命令模拟 只覆盖前三步，保留上游 Flash，不能用它证明当前 Common 的 Flash 身份。

工具只向新目录写入。输出是供核查的 LF 文本子集，包含 22 个原宿主文件对应的结果和四个新增 include。源清单按相对路径排序，对每行 `SHA256  相对路径` 加 LF 后整体取 SHA256。上游宿主规范化清单为 `22affb33…`，最终为 `2f9dcded6fce492f57d2741ab9550d6e32dddf86660c156486da9e471046239b`。独立历史命令测试归档的 26 个文件与本次重放逐件相同。最终 `src/flash.inc` 为 `aba18859…`，头还与双编实物逐字相同。错误、缺件、陈旧输出目录均须拒绝，失败目录不再使用。

宿主构建另需上游完整 CMake 工程。原 `CMakeLists.txt` 使用 `KUNLUN_PREBUILT_KERNELS` 复制列举的程序，编译 `src/k200.cpp` 与 `src/q4-layout.cpp`。历史配方使用 GCC 12.3、Ninja、Release、关闭 benchmarks、构建前缀映射到 `/build`。实读 5287 的 ELF，`DT_RUNPATH` 包含两项相对路径和两项 SDK 绝对路径，来自上游 `CMAKE_INSTALL_RPATH`。迁移 SDK 目录或更换编译器后必须重核产物。外层五件迁址重建时复用了此库。

## 镜像实物链

[正式构建输入](build-inputs/SHA256SUMS) 保留 AUTO/EVO、历史 374 检查器及 M64 暂存器的原始字节。AUTO 来自原 MAIN54，EVO 与 M64 来自原 MAIN55。两处相同的 374 清单在正式目录只存一份。M64 暂存器只接受另行核准的修复程序和原入口，机器源码、日志与完整历史编译步骤从固定历史提交查阅。旧构建、原报告及原清单应以各自历史提交复验。

以下摘要按 [images.py](../../../runtime/dense_q4/images.py) 的规范排序，按整行而非文件名。旧值只在摘要对照中使用。应在全新进程启动前核全量 384、固定 `KUNLUN_KERNEL_DIR` 和实际映射，上游 `src/k200.cpp` 的 `kernel_directory` 缺省会回落到库相对目录，`load_kernel` 对已缓存的函数直接返回。运行中换路径不能证明已切换程序。

| 数量 | 清单摘要前缀 | 与前一组的逐文件差异 |
|---:|---|---|
| 374 | `f400edcd` | 上游原始归档，禁止运行 |
| 374 | `e6904473` | 三项修复 仅替换 combine-2pass 的 pt、pt-tile、sdnn 三个 bin。旧 M64 仍在，仅供原构建对照 |
| 374 | `c8545016` | M64 修复 仅换 pp-flash-attn.bin，`b69784a3` → `949a1daa`，入口不变 |
| 384 | `a21c477d` | 原 374 全同，加 visible57、slots58、rows58、KQ-row58、PV-row58 各一对入口与程序。每对均核两次归档输出 |

- 旧 `group56/whole57/public/build.sh` 会复制 `kv57/public/kunlun-kv-max-visible57.xpu`，公开目录未附这份输入。ROW58 的两个 CL 源和两份消费端生成材料也需另行取得。旧 `capture/public/build-lib.sh` 钉的是构建时的 `e6904473`，不能直接拿它验运行目录。禁止为重建而放宽程序门。
- 上游 Git 中 `kernels/kunlun-pp-flash-attn.xpu`、`flash-kq-device.h`、`kunlun-flash-pv.xpu` 是 LF，历史原件是 CRLF。逐个核对 LF 后与原 Git blob 一致。三者的 LF 摘要分别起于 `b7e8f25e/57a93ae2/78b89a03`，历史原件为 `097e78db/95acabe6/94531147`。直接用 Linux 检出件会在原始字节门失败。不能统一转换混合换行补丁或忽略失败。
- 192 份 bin 按 256 B 向上取整再加 256 B。最大原始长度 16032 B 的 `kunlun-w8-pp-gemm.bin` 装载正好 16384 B。清单存在不代表实际命中，实机计数和数值须另验。

## 许可

Common 派生、原补丁与 ROW58 宿主变换保留 [MIT 声明](../../../runtime/dense_q4/group56/public/LICENSE.kunlun)，作者署名按原文，另保留 [EVO 与 M64 的原许可](build-inputs/LICENSE.kunlun)。重放器及测试按 Apache-2.0。外部 XRE 4.33、XDNN 20220919、XTDK 2.7.98.2 和程序二进制按各自来源、上游 `THIRD_PARTY.md` 与持有人的授权核定。本目录不附 SDK、设备源、二进制、现场验收头、模型或认证材料。
