# 受限的 Bonsai 27B 分页注意力诊断

此可选目录针对受核验的 Linux x86-64 主机及其 CPU 指令集，依赖同一安装树中的 libk2rt.so。单个物理 K200，只用 PD0。libk2rt_pa.so 内含已核验的双头共享 KL1 镜像。宿主保留 GGML 0.27 的模型加载、tokenizer、PTQ1_0 权重、GDN、图执行、原生参考和最终采样。Q8_0 压缩缓存、在线 softmax 和 PV 在 PD0 计算。每层设备结果通过原生 PV 门后才写入图。生成四个内容 token 的两轮诊断固定使用 16 个提示位置、8 位置前缀和 8 位置块。其他模型、形状、长上下文、PD1 和多租户不在该入口范围内。

## 文件与装载

保留本目录全部文件，使用已有的 K2RT 根目录。外部提供受测版本的 XRE、CPU 版 llama-prism 与其 GGML 依赖、许可模型和固定提示。版本由 profile.json 中的各文件 SHA-256 限定。先核对发行清单，使用 Python 3.10 以上版本。以下两条检查仅验证文件和动态装载，不创建流或发射设备工作。APP 是本目录绝对路径，K2RT 是含 libk2rt.so 的绝对目录，XRE 是含 libxpurt.so.1 的目录，CPU 是含 libllama.so.0 和三个 GGML 动态库的目录。

```sh
python3 -B "$APP/profile.py" check "$K2RT" "$XRE"
python3 -B "$APP/profile.py" check "$K2RT" "$XRE" --cpu "$CPU"
```

## 受控执行

profile.py 只核验固定输入和依赖并装载进程。它不提供机器授权、共享锁、独占窗口、超时、健康监控和恢复。执行人须在外层逐次核验身份、进程、共享锁和独占条件，设置 core 文件上限为 0，分别用新的受保护空目录作为工作目录，日志写在外层。每次先核对全部实际加载的库。设备注册、回读与关闭即使零发也需要独立许可，最长 30 秒。零发审计成功、两 PD 任务均无变化且外层恢复验收通过后，才可单独核准 120 秒内的完整入口。任何异常停止扩展，不重发。

```sh
python3 -B "$APP/profile.py" audit "$K2RT" "$XRE"
python3 -B "$APP/verify_full.py" "$AUDIT_DIR" audit
```

```sh
python3 -B "$APP/profile.py" run "$K2RT" "$XRE" --cpu "$CPU" --model "$MODEL" --prompt "$PROMPT"
python3 -B "$APP/verify_full.py" "$RUN_DIR" run
```

每个进程使用独立所有者，四块申请合计 1145024 B，包含所有护栏。整模固定一次绑定、144 次 PD0 提交和流等待，PD1 零提交。3840 条以下的 SDK 事件须准确匹配校验程序重建的 3800 条记录，零发为 24 条。pa.json 和 xre.csv 位于工作目录，完整诊断另写 layers.bin 和 outputs 子目录。所有层记录和生成内容应按私有数据保管。独立的逐层 FP64 和全词表复算使用源码中的 tensor/paged_attention/inspect_full.py。

## API 生命周期

调用方只使用 full.h 描述的进程内诊断 API，严格单线程、每进程一次。pa_full_open(0) 后直接 pa_full_close(0) 即零发。pa_full_open(1) 后按起点 0、8、16、17、18、8、16、17、18 顺序遍历 16 个注意力层。每层先 pa_full_write 提交新增 K/V 和首次页号表，再调用 pa_full_run 提交原图量化后的 Q，核对实际输出，成功后进入下一层。页表、偏移和数值的构造见源码内的 paged.hpp、bridge.hpp 与 full_hook.hpp。关闭调用 pa_full_close(0)，中途故障仅执行 pa_full_close(1)，未确认完成时由外层隔离。应用不接触外部设备地址或跨 PD 指针。该 API 用于这一个受限诊断，还未作为稳定公共 ABI 发布。
