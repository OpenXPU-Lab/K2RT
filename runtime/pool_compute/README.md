# 常驻权重的 INT8 全连接

从 K2RT 根目录执行 `bash runtime/pool_compute/build.sh /tmp/pooled-fc "$VENDOR"`。需要 Linux、Rust 1.85 以上、C11、C++17、Python 3 和含 `xre`、`xtcl` 的 KL1 SDK。构建脚本只执行宿主回归和替身程序，真实设备文件仅为 `bin/k2rt-pool-fc`、`bin/libk2rt.so`。在已准入的独占窗口内核实目标 SDK 身份及 `ldd -r` 后，从每次新建的空目录启动。

```sh
/path/to/k2rt-pool-fc run 0 small
python3 -B /path/to/runtime/pool_compute/verify.py . run 0 small
```

- `audit` 只做一次分配、上传、整块回读和释放，输出空文件。`single` 发射一次，`run` 发射一冷三热，分别写一份或四份按轮拼接的小端 FP32 行主序 `y.bin`。仅退出码为零且出现 `PASS pooled-fc` 时读取本次 `receipt.json`。`verify.py --hashes` 可在无 SDK 环境独立导出内置样例的期望 SHA-256。
- PD 取 0 或 1。small 为 M/N/K = 32/128/128，medium 为 128/1024/1024。可在 single 或 run 命令末尾追加 `W.bin X.bin`。W 是一份 N×K 有符号字节，X 是按轮拼接的 M×K 有符号字节。均为连续行主序，范围 −127 到 127，输入最大值固定为 127。程序逐元素对照整数点积。独立 Python 验证器限于内置样例。
- 每轮申请六份租约。W、Xmax、Wmax 首次上传，归还后凭三个不可变键重新取得。X、Y、Ymax 每轮都初始化。每份区域前后各 256 字节护栏，六份全部下载后才归还。核对所有护栏和只读输入的全部字节，输出 Y 逐值对照，Ymax 的四个 FP32 字仅回读，未约定数值。每轮计数为累计值。热三轮的复用分母为 18 次外部申请，其中 9 次常驻命中。复制量包含护栏和初始化。`compute_wait_ns` 只覆盖同步 FC 接口，含身份、范围校验和指定流等待，排除上传、下载、CPU 核对与文件操作。
- 集成时链接 `kl1.cpp` 和 Rust DSO，通过 [独立接口](../../include/k2rt_pool_compute.h) 的 `k2rt_pool_compute_open_kl1` 打开后再用池表创建 arena。可信提供者只在打开时绑定。原始地址仅在后端提交回调内借用，计算上下文拒绝池地址查询。每个租约须来自同一所有者、代次、PD，六者各异。除无护栏的纯输出 Y 外，所有区域需完成整块初始化。权重不可就地写入。允许独立接口支持的形状并不证明 SDK 对每种形状的设备结果。
- XDNN 使用 `set_stream(stream, false)` 借用唯一非空流，前后校验 `get_stream()`，计算只由 `xpu_wait(stream)` 证明完成。阻塞式 XRE 拷贝与默认流等待单独处理。Rust 在调用提交前锁定流；任何提交或等待错误都令上下文永久失败。已接纳计算可经 `buffer.drain` 再等同一流，成功也只允许收尾。实际 SDK 提交或复制出错、接纳状态无法证明时，适配器拒绝解除隔离，禁止释放底层 HBM。仅在 Rust 消费关闭时回调一次 SDK 释放。失败时保留首错、通道和关闭状态供窗口负责人处理，禁止把进程退出当作完成证明。
