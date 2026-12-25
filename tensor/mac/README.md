# SDNN INT16 的离线核验与独立传输测试

当前只核验外部镜像、宿主参数约定和 HBM 字节传输。计算入口 `mac.c` 是此前用于 CPU 替身对照的实验代码。其计算路径不在本轮设备准入范围内。历史生产脚本和以往其它镜像上的执行记录均不能作为这个核的运行依据。

## 离线复建

使用外部提供的私有归档、原版 XRE 和 [固定配置](../../tools/kl1/README.md) 生成的 Rust `libk2rt.so`。不得将 SDK、私有示例或含镜像的构建产物作为公开源码分发。下列命令从源码根目录执行。GNU objdump 仅解码文件，不加载也不执行 SDK。

```sh
mkdir -p "$IMAGES" "$CHECK"
bash tensor/mac/rebuild.sh "$HARDWARE_ARCHIVE" "$IMAGES"
python3 -B tensor/mac/inspect_abi.py "$XRE/so/libxpurt.so" "$XRE/include/xpu/runtime.h" \
  "$HARDWARE_ARCHIVE/originals/sd15-kernel-build/community/k200_pipe_bench.cpp" "$IMAGES" > "$CHECK/abi.json"
bash tensor/mac/build_transfer.sh "$IMAGES" "$XRE" "$RUST_LIBDIR" "$CHECK/transfer"
```

`build_transfer.sh` 用 `K2RT_COPY_ONLY` 独立链接 `sdnn-transfer`，检查 XRE 导入白名单，然后只在临时 SDK 替身上执行成功样例和八项失败样例。失败包括守护区、补零和有效载荷损坏，以及分配、释放、上传、等待和读回错误。生成可独立复查的 `expected.json`、四份 `reference/*.guarded` 和 `xre-imports.txt`。该二进制没有注册、设置内核参数、配置网格或提交任务的 SDK 导入，不链接 `mac.c`。

## 零任务传输

只有设备窗口负责人在核验 ELF、Rust、实际加载的 XRE、设备身份、独占状态和健康检查后，才可在全新空目录使用 `/absolute/path/sdnn-transfer --transfer-only`。此命令只选 PD1。所有者为 Rust 通用缓冲表，先完成代码的分配、上传、默认流等待和整块读回，再依次处理 A、B、C。四块同时保留到最终回收，区间必须对齐、互不重叠且低 32 位不得回绕。

| 内容 | 有效区 | 传输长度 |
| --- | ---: | ---: |
| 代码 | 4056 B 加 40 B 零尾 | 4224 B |
| A | 128×64 个 INT16 | 16512 B |
| B | 64×64 个 INT16 | 8320 B |
| C | 128×64 个 4 B 哨兵 | 32896 B |

每块两端各有 64 B 守护区。代码 SHA-256 为 `39bbdbf87e48e8bda1f5713de1795d7078763209a1f1712759b85392f87eb63d`，补零后为 `3b640ab0b5b7da52605881dfe2185a0c1c781cef09693fd0342e09de93930d9c`。完整上传和回读各 61952 B。成功后将 `xre.csv` 和 `roundtrip.bin` 带回，由独立 Python 参考重新生成内容、检查调用次序和四个释放地址。还需独立检查设备任务计数保持不变。

```sh
python3 -B tensor/mac/transfer.py "$IMAGES" --check "$CASE"
```

## 注册传零时，参数字数如何确定

[inspect_abi.py](inspect_abi.py) 绑定 SDK、头文件、历史示例、当前实验桥和镜像的确切摘要。仅就 Linux x86-64 的 XRE `9eb81f80…` 而言，`xpu_create_sd_func` 在 0x9b11 将第五个实参写到句柄偏移 0x18。历史示例与实验桥都传零。设参时，SDK 按 4 B 向上取整每段长度，以偏移加该长度的最大值更新本线程的参数结束位置。配置网格/流的函数使用另三项线程局部变量。

十次成功设参时，C、A、B 三个 64 位指针的偏移为 0、8、16，其后七个 32 位值的偏移为 24 到 48。若当前线程初始记录为零，结束位置为 52 B。`xpu_launch_async` 在 0xa8ab 用该位置右移两位得到的 13 覆盖同一字段，显式流的一条队列路径将含此字段的句柄内容复制进请求。这里没有调用 SDK。历史示例使用了不同尺寸和默认流。设参失败后滞留的更大偏移、内部其它路径、设备取指和片上存储访问不由这份证据证明。不得据此打开 SDNN 计算。
