# INT8 FC 与历史 DMAIN 复验

## INT8 FC

历史 4096³ INT8 矩阵每批两份独立的驻留 X/Y，共用 W。XDNN 每域一条显式流，设置 `ncluster=1, nsdnn=4`。热分子为六批共 12 份完整输出，合计 `1,649,267,441,664` 次整数运算。时间按六段完整逻辑 `execute` API 累计。双域对同一份逻辑矩阵沿 N 分成 2048+2048。AB 批末同步为 PD0 97.315、PD1 97.648、双域 187.683 TOPS。BA 为 97.487、97.549、184.769 TOPS。数值由历史 `calls.csv` 复算，原计数、文件指纹和时间列均在证据目录。当前 1024 行 vendor03 使用另一形状、默认流与逐项等待，因此两组数字仅用于各自口径。历史复算

主控通过已有窗口入口发起工作。`--plan` 只在本地验证文件、指纹和命令。去掉它会执行授权实机工作，无需改动历史原件。`original` 逐字复制四份已锁定的历史 ELF，复验 AB 与 BA 的 `pd0/pd1/auto` 六臂。`qualify` 检查新探针的零提交、最小形状、4096³ 单域和 4096×2048×4096 双域。`matched` 使用同一固定输入的单域和 N 分片，双域各用同一宿主单调钟、主控 GO 与所有等待完成计时。

```text
python -B machine/tops04.py original tops-original01 --plan
python -B machine/tops04.py qualify tops-qualification01 --plan
python -B machine/tops04.py matched tops-matched01 --plan
```

`matched` 默认 `--profile baseline --cluster 1 --sync tail`。`--sync each` 保持两份实际输入与输出，改变每次或批尾显式等待。`--cluster 4` 固定几何其余项并切换 XDNN 簇配置。`--profile large` 扩到 `8192×4096×4096`，双域分片为 `8192×2048×4096`，先独立完成 `qualify`。新探针输出每批两份 FP32 全量精确整数比较与真实输入/输出 SHA。宿主从 C++ 计算的 SDK 首调用到最后等待为直接组件窗口。逻辑 API 调用、主机准备与读回、双域共同 GO 时长分别留证。

## 已修复原 DMAIN 镜像

原镜像 1196 B、SHA-256 `c01e376f67b973f25db58867ae285c3848f43bce6a5de89bd06f5b9dc1289d6b`。本地逐字复核了 ELF KERNEL、整段反汇编指令和实际两份历史源码。上传按旧注册规则零填至 1536 B，SHA-256 `71aa2350df993f23241bc7eab11f47f44a6793a0ac527be9ac881aa87c68616f`。其 ELF 节头原始文件对齐值为 1，载入 GM 后执行地址按 256 B 对齐。目标栈帧 8,224 B，反汇编的 DMAIN 生命期为 `lock → config → issue → fence → readmax → fence → unlock`，无嵌套。上传的完整补齐区及两侧哨兵在注册前与执行后回读。注册保留历史 SD route、PC 0 与实测的注册字数位 0，setter 严格写偏移 0、8、16、20、24 共 28 B。主控核对当前实际 XRE 4.33.0 及公共头文件摘要，历史清单保留 SDK 实际加载路径和符号核验。本轮不将该路径推定为两次运行的 XRE 库字节相同。镜像复核

`dma8` 固定 mode 2、8 worker，每个 worker 连续扫描互斥的 1/8 区段，每笔 2 MiB。16 MiB 对应每 worker 一笔，512 MiB 每 worker 32 笔。无需尾包。`cl32` 固定 mode 0、32 worker、每笔 8 KiB，消费历史输入每包的确定性样本。两臂使用同一个历史镜像和同一输入，下发相同逻辑总字节。DMAIN 校验分区最大值，CL 校验分区样本哈希。所有输入、输出和代码分配均在一个 4 GiB 地址窗口内、互不重合，且各自有两端 4 KiB 保护区。每次校验全部 512 个 32 位输出字，包括无任务核元数据，保留完整输出、输入 SHA 与跨主机传输计数。双域各自拥有独立输入，无 P2P。

```text
python -B machine/dmain04.py qualify dmain-qualification01 --plan
python -B machine/dmain04.py sweep dmain-sweep512-01 --size 512 --plan
```

`qualify` 先完成两域的 16 MiB 审计、单发与双发，再做 64 MiB。其后 `sweep` 可按 `--size` 选择 64、256 或 512 MiB，同尺寸交叉验证 CL 和 DMAIN 两条路线，再跑单域和两个顺序的双域。逐轮保留实际开始、提交返回和完成等待时间。双域聚合分子为两个独立工作集的字节和，分母为同一主机时钟下的最早提交前至最晚等待完，另保留从 GO 到收齐 DONE。全部吞吐以逻辑请求字节计算。物理总线计数与设备内时钟当前留空。
