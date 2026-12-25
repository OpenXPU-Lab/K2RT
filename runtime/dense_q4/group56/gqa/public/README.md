# QKV56 与 GQA 视图

依赖 FFN56 的公共头文件、MIT 许可和测试脚手架，沿用 K2RT Apache-2.0。引用自 [kunlunK200_lib 1fbe0d8c](https://github.com/UnagiDojyou/kunlunK200_lib/tree/1fbe0d8ccf588ddb355c9ea093fa5d1ad156db40)。不带第三方 SDK、模型或设备镜像。

## QKV 连续投影

[k2rt::qkv56::run](qkv56.hpp) 输入 X 为 M×2048 F32，三份原生 Q4_0 权重的 K=2048，N 依次为 2048、256、256。M=1..512。输出为三块独立连续 F32。借用和生命周期见 FFN56。使用原 simple V7，A 原三次独立编码，B 一次 quant prepare 与三次共享投影，同一层同一份未改写的归一化输入。保留每个独立 FC 和归约顺序，无跨层缓存。B 少两次输入编码并增加一次 prepare 同步，不能由此推断加速。此入口只做线性投影。必须由主线核实各层 GGUF 原类型和同源输入。任一非 Q4_0、需要 bias、原图 Q/K 规范化或位置编码都由适配层保留相应处理。禁止将其他位宽强转成 Q4_0。

```cpp
namespace q=k2rt::qkv56;
q::Weights ref{q::borrow(wq),q::borrow(wk),q::borrow(wv)};
const auto b=q::sizes(m);
q::Call req{pd,m,epoch,{x,b.xq},{query,b.xq},{key,b.kv},{value,b.kv},k2rt::ffn56::Mode::shared};
auto rc=q::run(workspace,ref,req);
```

## 断网验收

```sh
bash build-qkv.sh "$FFN_SOURCE" "$R" "$KL" "$RUST" "$OUT"
```

一次性目录中对 FFN56 的测试壳应用 qkv56.patch，不修改原文件。复用原装 K2RT 的 Rust arena 与准入。离线双编 SHA256 为 2b4d8ecee4eefa5738b3f91f2871edece0a85af1c38a6ac84b65812e8d558c91，14 组宿主正例及 78 负例通过。两域均用标记算术。M512 时原 arena 12389888 字节，另计工作区和厂商分配。仅授权控制器可按 FFN56 同样身份和运行前置条件执行。

```sh
qkv56 --plan 256 "$M"
qkv56 check "$PCI" 256 "$M" "$Q" "$K" "$V" "$X" "$PREFIX"
qkv56 timing "$PCI" 256 "$M" "$Q" "$K" "$V" "$X" "$NEXT_PREFIX"
```

两种模式都导出 .q.f32、.k.f32、.v.f32。check 要求 AB 全矩阵逐字相同，timing 两次预热及 ABBA+BAAB 同样核对全部输出。每个 B 必须真实 prepare 一次并消费三次，A 为零。诊断与计时不得混用。

## GQA 描述符

[views56.hpp](views56.hpp) 仅构造 Flash4Layout 并调用原 flash_attention_reason 验证，未调用 Flash 设备程序。D128、16 查询头/2 KV 头、单序列。旋转后的 F32 Q 和 F32 Y 物理布局为 [M,16,128]。K 和 V 必须已经完成必要的 RoPE、变换、F16 写入。可选物理 [S,2,128] 或 [2,S,128]，两份必须同布局，S 是 32 对齐的物理槽数。传原图 scale 和 F32 [M,S] 加性 mask，按绝对位置遮蔽未来和无效槽，不能仅按分块内局部位置生成。K/V 的物理尾部即使已遮蔽也可能参与峰值计算，不能随意裁剪或替换。未实现 KV 事务或缓存失效策略。

layout_test.cpp 链接真实库，覆盖 42 种视图、6 个负控和分块起止地址。M>128 的原 large-PP 路径会按查询轴 128 分段。该检查不保证内核精度。未使用独立 kunlun-pp-flash-attn 快路径，也未将旧调度争用问题当成已修复。
