# KL1 进程内镜像驻留

旧版 `bind` 在 `xpu_create_cl_func` 前置位 `registered` 和 `pinned_mask`。旧版 `close` 可以释放已同步的模型缓冲，随后因 `registered` 返回 `K2RT_BUSY`。归档 XRE 4.33.0 和 4.31 的 `xpu_create_cl_func` 都创建 56 B 宿主描述符，直接保留代码地址及符号字符串指针。两版导出均缺少可验证的函数退役接口。

在第一次 `k2rt_v04_open` 前设置 `K2RT_V04_RESIDENT_IMAGES=1`。在独立、已经准入的进程中载入一个 provider。每轮使用同一线程和同一组 PD、XRE ordinal、generation、PCI 与 model 调用 `open`、`bind`、分配/上传、`launch`、`wait`、结果读回及 `close`。成功的 `close` 置空会话句柄并允许下一轮 `open`。每个已注册域保留其代码所有者、符号、XPUFunc 和原命名流，模型数据所有者独立关闭。未注册域关闭其命名流。热重开继续校验实际硬件身份和每次绑定的镜像内容。

每域最多 32 个符号、16 MiB 对齐代码。只有同符号、字节数、SHA-256、PC、发射配置及参数类型都一致才能命中缓存。使用同名但不同元数据或内容的镜像返回不支持。进程内模型缓冲 ID 和驻留模式的 kernel ID 单调分配。设备故障保持首个错误并禁止后续重开。仍有提交待同步时 `close` 返回 `K2RT_BUSY`，同一线程可调用 `wait` 再关闭。

设置 `K2RT_V04_RESIDENT_TRACE=1` 可在每次关闭时记录实际释放计数、保留镜像个数和对齐字节数，以及故障与资源保留状态。`pinned_mask` 仍包含进程持有镜像的域。旧模式继续使用原关闭约定。

由窗口负责人在已锁定并准入的设备上运行固定 SIMD v2 解码验收。保留源码树内的目录结构，入口从正式 `runtime/native.py` 取 ctypes 声明，并沿用该模块的编译器依赖。宿主替身脚本不参与此入口。

```sh
python3 -B resident_reopen.py --provider "$PROVIDER" --image "$DECODE_BIN" \
  --pd "$PD" --ordinal "$ORDINAL" --generation "$GENERATION" \
  --pci "$PCI" --model "$MODEL" --cycles 64 >resident.jsonl 2>resident-close.log
```

脚本固定已归档的 3636 B `decode.bin`，逐字核验每轮 32 个输出和两端各 64 B 护栏，并在热轮检查前一会话的 kernel 和数据缓冲不可用于预检。每轮预期 `close=0`、空句柄并释放三个数据缓冲。首轮代码上/下传各 3648 B，后续均为 0。独立采集驱动会话、队列差分、HBM 窗口基线与峰值，以及退出后的健康和恢复。

`host-check.sh` 在 CPU XRE 替身中额外测试 80 轮双域重开、调用方 DSO 引用释放、容量上限、过期句柄、并发/代际/进程拒绝及五类故障。真机 `mxlife02` 分别由两个进程在 PD0 和 PD1 各运行 128 轮。256 轮全部关闭并清空会话句柄，每域 127 轮验证前一会话的两个旧句柄被拒。每域的 128 次真实提交均在目标队列，独占窗口首尾 HBM 为零。真机原件
