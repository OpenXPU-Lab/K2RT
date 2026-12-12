# KL1 SiLU×gate

`k2rt_matrix_silu_scalar` 与 `k2rt_matrix_silu_vector` 均执行 `SiLU(gate) × up`，入参依次为 gate、up、输出三个设备指针和 `u32 elements`。三个张量为连续 FP32 视图，地址 64 B 对齐。元素数介于 16 和 4,194,304 之间，按 16 对齐。调用方持有三个互不重叠的 `elements×4` 字节视图。参数共 7 个 u32 字，入口 `pc=0`，启动配置 4 簇 ×16 核。原 v0.3 的最后一个参数是行数，接入这两个新入口时用 `T×FFN`。

标量候选沿用原版 exp 衰减近似、四次 reciprocal 修正和最后两次顺序乘法。新分工使用最多 64 个逻辑核，长度至 16,384 时按 64 个元素分段，较大长度按 128 个元素分段。每个工作核对负责的分段各读一次 gate 和 up，再写一次输出。

SIMD 候选在每八个元素中保留相同的 FP32 运算顺序与常数，包括 ln(2) 分裂、八级 Horner 和四次 reciprocal 修正。SIMD 接受 `2^-24 ≤ |gate| < 64` 与 `2^-24 ≤ |up| ≤ 2^40`。任一元素越出此域，整组使用同一个原始标量算式。冻结真实输入中的 SIMD 候选组为 decode 755/768，prefill 21,140/21,504。宿主逐字比较覆盖符号零、非正规数、非有限值、原版指数截止条件和短尾。设备 SIMD 舍入和真实整图需要各自的数据证据。

## 独立复建

```sh
bash tensor/kl1_epilogue/build.sh /archive.tar.gz /evidence/a > /evidence/build-a.log 2>&1
bash tensor/kl1_epilogue/build.sh /archive.tar.gz /evidence/b > /evidence/build-b.log 2>&1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m tensor.kl1_epilogue.fixture /evidence /model.gguf /reference
bash tensor/kl1_epilogue/check_host.sh /evidence/fixtures > /evidence/host-check.log 2>&1
python3 -B -m tensor.kl1_epilogue.review /evidence /legacy/silu_mul.bin
```

两份构建在彼此独立的断网 Linux 容器内执行。fixture 从冻结 MiniCPM Q8_0 及其归档 token、KV 验证 CPU 首层，并保存 SiLU 前的 FP32 gate/up。设备实验还需要独立的资源授权、内核准入和输入校验。公开包不包含现场调度器和测试捕获。
