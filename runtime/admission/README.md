# 逻辑卡 HBM 协作准入

Linux 下，当前 FC 和行归约（含两节点图）以有效 UID 和经设备接口核验的 PCI 地址绑定抽象 Unix 数据报套接字。当前适配器仅接纳 0000:01:00.0。需要相同网络命名空间、相同 UID 视图和使用此协议的客户端。独立 SDK 进程、旧套件或其他命名空间不参加协作。外部设备窗口、健康检查和实际分配回执仍然必要。没有全局配额、排队公平性或内存回收承诺。

- FC 在 load 内重新探测、规划、复查并收齐物理分配回执。关键信息随 LOAD 包以 SCM_RIGHTS 交给进程，工作端在分配结束后、发回复前关闭自己的描述符。私有协议升版，必须成套升级 FC 库及 worker。公共 ABI 未变。竞争返回 K2RT_BUSY，尚未装载的句柄可重试。info 不承诺容量。
- 行归约在探测前取得凭据，两个子进程继承它，活动端在 READY 前释放，空闲端也须确认。父进程在调用 gate 前释放。分配期间的填充、传输和校验仍在此区间内。热执行、外部 GO 屏障、结果回读均不持锁。
- 父进程崩溃时，排队中的描述符和仍能分配的工作端继续持有该名字。最后一个文件引用消失后才能重新准入。描述符设置 CLOEXEC，调用方在此区间自行 fork 且长期不 exec 或退出会延长占用。避免并发 fork、回调重入、异步取消线程。任何丢失回执、单端错误或关闭失败均须独立核实硬件恢复。凭据释放只允许下一次重新探测。

## 离线复核

在源码根执行以下命令。构建使用与 FC 相同的工具链，额外需要 libcrypto.so.3。新建输出目录。测试仅运行模拟工作进程。

```bash
bash runtime/admission/build.sh /tmp/candidate "$VENDOR"
bash runtime/admission/test.sh /tmp/candidate/fc/bin/libk2rt.so
bash runtime/admission/contest.sh /tmp/candidate /tmp/kit "$VENDOR"
python3 -B -S runtime/admission/replay.py ../evidence/admission
```

归档中当前源码对应 evidence/admission/v1/candidate/{fc,cap}/bin。竞争工具在 evidence/admission/contest/kit/bin，沿用相同的动态库和 FC worker。before 保存修改前 FC v3、归约 v2 的差异源码和二进制，重建旧版需将 before 下的 backends、tensor 覆盖到另一份源码副本。旧结果只归属于对应的套件。

独立竞争工具仅接受 0 档。两端归约各分配一个块，在填充回调期间暂停，独立 FC 客户端先观察 BUSY，再于归约已驻留但尚未 GO 时在同一句柄重试有保护区的零发射审计。客户端退出后复用容量工具的 READY 门。真机结果由窗口单独核验，使用 `python3 -B runtime/admission/verify.py RUN_DIRECTORY` 复核竞争与容量文件。CPU 模拟的内存视图按进程独立，不能据此推断实际页数或设备并发性能。

## 镜像与入口准入

`image_review.py` 校验静态信任清单中的真实源、编译器记录、目标 IR、ELF 入口、参数 ABI、提取的代码和完整补齐区。内嵌样例再从宿主 ELF 的实际只读符号取字节，与 C 数组和设备 ELF 逐字节对照。生成样例校验降级后的计算 IR。加上 `--verify-tools` 同时核验封存工具链和其中五个可执行文件或链接输入的实际字节。

从源码根运行以下离线入口。需自行提供通过固定摘要校验的归档与源码。测试包含移动入口、阶段、形状、目标域、代码、宿主对象、补齐、未审工具和 R3 归因字段。

`K2RT_IMAGE_ARTIFACT_ROOT` 中各镜像的文件以 [准入清单](image_catalog.json) 的相对路径存放。文件名和内容均须与原构建记录匹配。

```sh
python3 -B runtime/admission/image_review.py --root "$K2RT_IMAGE_ARTIFACT_ROOT" --verify-tools
python3 -B runtime/admission/test_images.py -v
python3 -B runtime/admission/r3_image_review.py --device "$K2RT_R3_DEVICE_RECORDS" --source "$K2RT_R3_MODEL_SOURCE"
```

现有 IQ2 单块构建在 `tensor/grouped_iq/host.sh` 调用编译校验并从冻结源码生成正常载入入口。构建产物固定外置镜像策略。运行时实际文件快照和 3200 B 上传区均匹配 SHA，目标域由当前 K2RT 会话检查，完整缓冲区读回后再绑定 SDK 函数。全宽 IQ2 和 GFX 仍使用各自原始派生入口。KL1 q1 内嵌和 q2 生成产物仅在离线入口覆盖，运行时接入范围为 IQ2 单块和 SD1.5 W53 的独立入口。

R3 原件能关联第一次 PD1 错误到 prefill T=128、第 0 层和 1752 B 的宿主内嵌 `g.ufn6`。设备实际取指内容、故障 PC 和原因均未取得。decode `g.ufn7` 只保留条件路径及外置文件身份。两条路线均缺少所需的编译证据，保持 HOLD。
