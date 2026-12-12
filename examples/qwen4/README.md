# Qwen4 原量化专家与完整请求

## 证据与范围

运行以下命令复算。路径以 K2RT 源目录为起点。首条需要自行提供含 `otherids.json`、`catalog0.json`、`catalog1.json` 的原始证据目录。

~~~sh
python3 -BS examples/qwen4/model.py "$EVIDENCE_DIR"
python3 -BS -m unittest discover -s runtime/moe -v
bash tensor/iq_grouped/build.sh "$ggml_source/ggml-common.h" "$output"
python3 -BS runtime/moe/check_iq.py "$output/libk2rt_iq_grouped.so" "$ggml_source/ggml-common.h" "$fixture"
gcc -std=gnu11 -O2 -fsanitize=undefined -fno-sanitize-recover -Itensor/iq_grouped examples/qwen4/test_route.c -o "$output/test_route"
"$output/test_route"
~~~

只读 `ggml-common.h` 和专家捕获样本由调用者通过 `ggml_source` 和 `fixture` 指定。构建校验表头 SHA-256。编译与链接使用 Linux x86-64 的 GCC，运行需要 AVX2、FMA 和 F16C。调用者提供连续原权重、含分组和的 Q8_K 行指针和独立 FP32 输出区，长度和状态码见 [C ABI](../../tensor/iq_grouped/iq_grouped.h)。Python 的 [分派绑定](../../runtime/moe/iq_native.py)提供小样复算入口。

主图 40 层，每层 256 选 8，另有一层 NextN。30 层含 GDN 投影，10 层为全注意力。三段实际 gate、up、down 类型如下。

| 层 | gate | up | down |
|---|---|---|---|
| 0–23 | IQ1_S | IQ1_S | IQ2_XXS |
| 24–31 | IQ1_M | IQ1_M | IQ2_XXS |
| 32–39 | IQ2_XXS | IQ2_XXS | IQ2_XS |

CPU 使用原来的 Q8_K 块、网格索引和奇偶符号，逐组恢复有符号整数点积。IQ1_S 保留 32 元素分组的和修正，IQ1_M 另用八路偏移点积，IQ2 保留 1/8 终缩放。与原 x86 顺序一致，每块使用 FP32 FMA，末端按固定八路顺序归约。一个专家的相同权重一次解包供 4、2 或 1 行使用。权重始终保留原始 GGUF 块。此路径显式使用 CPU，不发起设备传输。

实际单行抓取的 8 位专家，三个投影分别核对 4096、4096、16384 个字，和原捕获逐位相同。使用 host SwiGLU 和重新打包的 Q8_K 后末端按原路由分数与槽次序归并，2048 个字逐位相同。七行是该样本的重复调度测试，另外两种量化各 77 字是独立标量构造验证。四行性能对照只测派生输入和同一位专家，含 Python FFI 调度。200 个 C 调度用例检查 1–5 线程、不同组长的行与槽覆盖，不代表真实模型吞吐。见 evidence/qwen 的 iq.json、build.log、route.log 和 unittest.log。

## 驻留与流式输入

912 个张量有效载荷共 21,261,327,872 B。第二卷仅包含 PLE 哈希表，160,003,584 行，每行 128 个 IQ4_NL 元素，72 B。文本按二元与三元历史各取八行，每个输入位置逻辑取 1152 B。model.py 支持按历史生成索引、从外部已核实的第二片按需读取原压缩行，使用 --summary 可传实际热请求的 summary.json。缺页、物理读盘和缓存访问需独立计量。未指定 summary 时使用预定的 13 个提示和前三个已知生成 ID。

扣除 PLE 与 NextN 后剩余压缩权重 9,254,277,632 B。以第 21 层为分界，两个连续分组仅权重分别为 4,632,271,872 与 4,622,005,760 B。未计 KV、运行时、重排和工作区。该切分只作静态容量参考。主图所有专家权重共 7,398,752,256 B，单位置各层八个选中专家对应 231,211,008 B。当前低内存应用为 CPU 文件映射，保留全模型，未在两域放置这些权重。

## 独占现场的完整应用

外层负责人先核对两片完整哈希、工具和链接对象身份，保持独占锁、服务和内存监控，逐次使用新目录。CPU 对照链接原 SDK 依赖，设备端任务增量及会话须保持为零。禁止仅凭链接或环境变量断言实际设备执行。

- cpu.py A 与 B 是原生 CPU_REPACK 对照及 IQ12 前填。首个 A 在加载期间触发换页保护，保留 evidence/device/qwen-a-01，不能产生生成速度。pd0.py 仅适用于旧 QSYS 适配器及原 CPU_REPACK，必须另行满足设备准入。
- lean.py L 在新目录复现原 libllama.so 身份，单独编译不预填 mmap 文件页的映射对象，保留只读 mmap，PLE 按需读，关闭额外 CPU_REPACK 和 NextN。未修改原件或系统配置。L 用作全图对照。M 为同内存策略下原生 IQ12 诊断，D 为新算子观察复算。关闭 Q4_K 重打包可能改变最后数位，旧 REPACK 对照差异独立保存。
- direct.py G 在 L 的基础上复现原 CPU DSO，单独编译图内路由并私有重链。M1 由各 worker 领取完整专家，多行由各 worker 领取不重叠的输出行区间，按专家分组解包并写回原路由槽。原图继续完成 SwiGLU、路由加权与求和。G 用原 vec_dot 逐字核对每个投影，同时以新算子的输出继续计算。R 使用同一私有 CPU DSO 关闭替代路由。分派源码为 route.inc。诊断包含 13 个固定输入、4 个真实输出、首请求与热请求，逐次核对 120 个投影、40 层、共 960 次调用，末层仅输出所需最后提示位置。验收要求所有分支原始路由相符，G 与 L 的四个完整热词表 SHA 一致，首热 ID 与停止状态一致。
- 数值通过后 RT 与 GT 使用同套对象、16 输出上限，关闭词表抓取及逐字对照。分别保存通向首个输出的请求时间、实际解码调用数、逐步时长与末词墙钟。多请求吞吐和设备占用率未由该单进程用例验证。

现场打包将 cpu.py、lean.py、direct.py、audit.py、route.inc、iq_grouped.h、libk2rt_iq_grouped.so 平铺至同一只读工具目录，D 另需 audit.hpp。单次使用 python3 -BS 加绝对脚本路径与上述模式，从空白可写运行目录执行。源码固定依赖于已核的 $K2RT_QWEN_ROOT 和对应构建对象，现场 qcpu.json、qmap.json、qlibs.json、qwen-runtime.json 记录身份。每次结果保存在运行目录的 qwen 子目录。每个运行的实际放行状态以独立控制器结论、样本与数值复核为准。
