# K2RT MAIN41 原生 IQ3_S 接入

`src/` 包含同步 C ABI v1、常驻 owner、MOE13 直接发射和 ID13 权重打包。适用单 token、Top8、隐藏维度 2048、专家中间维度 512，权重为原始 IQ3_S。八个实际专家 ID 和归一化权重按路由顺序传入。生产配置需要独立核对 llama.cpp 加载的 GGUF 与 owner 配置中的 GGUF 为同一文件。

`deployment/iq3s-layout.json` 保存已测模型的无路径部署数据。它保留文件标识、池分配次序、17 层中 Gate/Up/Down 的 GGUF 范围与 SHA-256、同层两个连续 GU 银行和 Down 银行的 ID13 SHA-256，以及容量设计中的 829 个其余张量。它不含实际地址、grant、设备身份、提示、激活或权重。清单 SHA-256 为 `3bc55843daab4875084041f017c34e9d877028d4cda509e354fd6fd2e46a817b`。

## Linux x86-64 构建

需要 Python 3.10+、Git、GCC 或 Clang 的 C++17 工具链、binutils 和 OpenSSL 3。导出目录旁放置 `llama/`，使用该目录的公共 `k2rt41-cache.h`。以下变量由部署方提供。私有侧编所需公开文件在 K2RT `70081a19e1fe9fbcacf41fd70a045eab4374dec6` 和 `74aadfb183894f4f250a192c3d7c03598dfc9f68` 中逐字一致。XRE 头、XRE ELF 和原 Rust owner 使用经授权和核验的外部输入。

```sh
sh provider17/build.sh "$PUBLIC_K2RT" "$XRE_INCLUDE" "$XRE_ELF" "$RUST_OWNER" "$PRIVATE_ROOT"
mkdir -p "$PLAN_DIR"
python3 -IB build_plan.py \
  --manifest deployment/iq3s-layout.json \
  --manifest-sha256 3bc55843daab4875084041f017c34e9d877028d4cda509e354fd6fd2e46a817b \
  --devices "$DEVICE_MAP" --devices-sha256 "$DEVICE_MAP_SHA256" \
  --assets "$ADMITTED_ASSETS" --out "$PLAN_DIR/plan.inc"
sh build.sh "$PLAN_DIR" "$PRIVATE_ROOT"
```

设备映射在授权控制器核实后另行提供。格式为 `{"schema":"k2rt.main41.devices.v1","devices":[...]}`，两个对象按 PD 0、1 排列，字段为整数 `pd`、`ordinal`、`pci`、`model`。`pci` 和 `model` 是 Native/XRE 设备属性，`ordinal` 为实际进程中的设备编号。输入摘要从授权控制器独立获取。

`kernels.json` 固定 `encode`、`decode12`、`sdnn`、`fold`、`combine`、`group13` 六个 ELF、设备原码和补齐镜像的长度或摘要，亦固定 `rom12`、`u_gu`、`u_down`、`params`。资产目录需有同名 `.elf`、`.bin`。工具验证完整 ELF、完整补齐镜像、原码 SHA 和零填充后才生成头。镜像准入、构建来源和 ELF 验证仍由实测控制器负责。`plan.inc` 仅用于部署编译，无默认内置计划。

应用共享库位于 `$PRIVATE_ROOT/lib/libk2rt41.so`，与 17 参数私有库放在同一目录。启用原驻留路径须设置 `K2RT_V04_ENABLE_SDNN=1`、`K2RT_V04_MIXED_ENGINES=1`、`K2RT_V04_RESIDENT_IMAGES=1`。C ABI open 接收一个绝对配置文件路径。配置文件首行是实际 GGUF 的绝对路径。经准入的镜像 `.bin` 和常量 `.bin` 与配置同目录。控制器独立钉住模型完整 SHA、资源占用、物理队列和退出快照。应用启动时校验 GGUF 长度及每个实际读取张量摘要，读回常量，并核对 Native 启动计数。运行进程只持有一个常驻生命周期。`K2RT41_TRACE=1` 只在诊断时记录路由及 X/Y 的原字摘要。

`K2RT41_CACHE` 可指定与 llama.cpp 共用的 NVMe overlay 清单绝对路径。冷加载只对被单个缓存区间完整覆盖的其余张量走缓存，部分覆盖时整张量从原 GGUF 读取。Gate/Up/Down 的原始读取、ID13 和入卡校验沿用原路径。冷加载继续按 8 MiB 分块和逐张量 SHA-256 验证，缓存的坏区间或内容导致启动拒绝。`K41 cached_upload_bytes` 记录从缓存读出的入卡字节。

## 私有 ABI 来源与隔离

`provider17/` 从固定公开源码复制经逐件 SHA 校验的最小文件子集。在新目录应用 `provider17.patch`，逐件核对结果。补丁对应已验 Q414 侧编，包含 17 槽描述符、其结构大小断言、验证后的 SDNN 绑定、实际 allocation 探测及 256 字节指针对齐。保留原 Rust owner 和原 XRE，不修改公共源、公共 16 槽头、原共享库或服务。生成库文件名为 `libk2rt-v04-native17.so`，Native ELF 版本为 `K2RT_Q414_1.0`。应用构建检查独立 NEEDED 与 ELF 版本。不要把 17 槽描述符传给公开 16 槽库。

按原输入复建后，私有 DSO SHA-256 为 `c9ba3811e6b3291143d6a2f835883aab22db8b3281142ba901548bfe0a80c304`。历史验证的 Rust owner SHA-256 为 `0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f`，XRE 为 `9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0`。侧编的源码沿用 K2RT 公开仓库的 Apache-2.0 许可。

## 无设备测试

`tests/manifest.py model` 与 `tests/manifest.py devices` 可生成只用于编译的合成 JSON。它们没有有效的模型和授权，不能作为实机配置。生产验证器仍要求真实的获准镜像身份。

```sh
python3 -IB tests/check_plan.py
c++ -O2 -std=c++17 -Wall -Wextra -Werror -Isrc src/pack.cpp tests/pack_smoke.cpp -o /tmp/main41-pack-smoke
/tmp/main41-pack-smoke
c++ -O2 -std=c++17 -Wall -Wextra -Werror -Isrc \
  -I"$PRIVATE_ROOT/source/include" -I"$PRIVATE_ROOT/source/backends/kl1/v04" \
  src/dispatch.cpp tests/dispatch_smoke.cpp -o /tmp/main41-dispatch-smoke
/tmp/main41-dispatch-smoke
mkdir -p /tmp/main41-overlay-fixture
c++ -O2 -std=c++17 -Wall -Wextra -Werror -pthread -Isrc -I../llama -I"$PLAN_DIR" \
  -I"$PRIVATE_ROOT/source/include" -I"$PRIVATE_ROOT/source/backends/kl1/v04" \
  src/pack.cpp tests/overlay_smoke.cpp -ldl -o /tmp/main41-overlay-smoke
/tmp/main41-overlay-smoke /tmp/main41-overlay-fixture
```
