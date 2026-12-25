# KL1 链接镜像准入

从 `src` 导入 `tensor.kl1_isa8.admission`。窗口可在补齐和注册镜像前调用 `admit_files(elf_path, asm_path, image=raw_path)`。内存调用使用 `admit_linked(elf_bytes, asm_text, image=raw_bytes)`。省略单独的镜像参数时，以 ELF 中提取的 KERNEL 为准。返回值携带 ELF 和 KERNEL 的 SHA-256、逻辑长度和完整解码词数。失败抛出 `ValueError`，首个有证据的不合格项会出现在异常中。

调用者提供锁定的 KL1 反汇编器生成的清单。接口按词校验 `.elf`、未补齐 `.bin` 和 `KERNEL` 清单，拒绝未解决的重定位。两个已退役镜像和已确认的跨代原字直接按字节识别。五类已知 SM DMA 也由原 opcode 识别，当前接口没有 SM 证明入口。静态准入还需要和各入口的启动几何、SRAM 约束、数值与设备健康检查一起使用。

在硬件8工作区根目录用 `python -B machine/isa8_admit.py regression ../..` 复算本地原件。回归使用实际通过的 MAC8、无 SM 向量镜像、两份故障镜像，以及改写机器字或清单的负控。回归原件
