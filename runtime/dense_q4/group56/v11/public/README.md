# K2RT Dense 1.1 同一工作区的 QKV 和 FFN

以 C++17 编译，包含同包 `public/ffn56.hpp`、`gqa/public/qkv56.hpp`、本目录和 K2RT 的 `k2rt.h`、`k2rt_dense_q4.h`、Common 开发头。按父版相同的 ABI、库身份和已修复的 374 项镜像清单启动。许可证沿用公共头的 Apache-2.0 和父版 MIT 声明。

```cpp
namespace c=k2rt::chain56;
c::API api{};
k2rt_request request{1,1,1,0,sizeof api};
uint32_t written=0;
if(k2rt_dense_q4_get_api(&request,&api,&written) || written!=sizeof api)
    return K2RT_VERSION;
// ctx 已由同一调用线程通过 api.open_device 打开，PD0，arena 和 I/O capacity 为零。
c::Group g{};
g.op=c::Op::ffn; // 或 qkv
g.mode=share ? c::f::Mode::shared : c::f::Mode::original;
g.generation=x_generation;
g.x={x_span,2048,m,4,8192};
for(int i=0;i<3;++i)g.weights[i]=borrowed[i];
for(int i=0;i<(g.op==c::Op::ffn?4:3);++i)g.out[i]=dest[i];
c::Evidence e;
return c::run(api,ctx,g.op==c::Op::ffn ? &kernel : nullptr,g,&e);
```

每个 borrowed 为 `{nullptr,&weight,packed_span,weight.generation(),&kunlun::runtime_mutex()}`，仅接受同构建、已驻留 CommonQ4Weight，整个作用域由调用者锁定权重和显存生命期。每个 span 为 `{真实分配基址,分配字节,视图字节偏移,0,0}`，禁止用视图虚构根或传失效 C++ 指针。GGML 侧先核同一后端、PD、F32、ne2=ne3=1、连续及末消费者，锁定 owner 和 X 的写入代次，再构造 Matrix。输入输出 64B 对齐，packed 256B。权重顺序 G/U/D 或 Q/K/V，输出顺序 G/U/H/Y 或 Q/K/V/全零。每行 FFN 中间宽 6144 或 5632，输出 2048。QKV 输出 2048/256/256。不支持偏置、裁剪、转置、共享临时区或在此组内残差加和。

调用前 workspace、Kernel、对应队列须空闲，释放外部量化租约。组内同一工作区串行，所有输出在成功返回后完成。不可跨 ctx 关闭或跨 X 写入保留量化数据。原 GGML 已共享的激活不可重复算作收益。组间可安全复用同一 workspace 和生命周期不重叠的输出分配。拒绝前置条件时仅允许执行原路线。K2RT_BACKEND、内部失败或计数不符必须终止本图并按 owner 故障处理，不重试或读出未完成结果。Common 可能进程级 abort，主控须隔离回收。

Evidence 可传空，启用时核实 workspace 的投影、显式准备、租约消费、拒绝增量。原模式为 3/0/0/0，共享模式 FFN 为 3/1/2/0、QKV 为 3/1/3/0。这里借用 workspace，未走 run_device，不会增加 dense 表的 submissions。V7 早返回不更新通用 quant_kernel_launches。独立诊断时按组作用域检查 M1 的 slot57 或 M≥2 的 slot62，原模式均 3 次，共享 FFN 2 次、QKV 1 次。共享会增加一次 prepare 的同步，不能把减少的量化次数直接换算成吞吐。

断网测试使用父版 GCC 工具链，导出 CXX 及对应 LD_LIBRARY_PATH，运行
```sh
bash v11/public/test.sh public gqa/public "$K2RT" "$KL" "$DENSE11_INCLUDE" "$DENSE11_LIB"
```
模拟使用标记算术和所有中间区字节核对。真实 DSO 调用只协商接口及规划，无设备打开。此项不证明板端精度或整图收益。复用父版两个设备验收程序测算子，实际借用入口仍需 GGML 端单独核验。
