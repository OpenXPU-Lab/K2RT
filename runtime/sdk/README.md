# Linux C SDK 张量交换

[k2rt_exchange.h](../../include/k2rt_exchange.h) 独立协商 ABI 1.0，可与已有 buffer、pool、dispatch、queue 表同时使用。普通缓冲由生产者保证数据已初始化，池租约由 Runtime 检查已完成的全量写入。

生产者和消费者在开 owner 的线程上协作。下例从同一个 64 B 缓冲借出 [3,4] 只读子张量，首元素位于第 20 字节，最早触及第 4 字节，可达范围宽 23 B。示例假定已取得 buffer 表和写入源缓冲。

~~~c
k2rt_exchange_api_v1 exchange;
k2rt_request req = {1, 0, 0, 0, sizeof(exchange)};
uint32_t written = 0;
assert(k2rt_exchange_get_api(&req, &exchange, &written) == K2RT_OK);
assert(written == sizeof(exchange));

k2rt_exchange_layout_v1 layout = {
    .dtype = K2RT_EXCHANGE_U8, .rank = 2, .offset = 20,
    .shape = {3, 4}, .strides = {-8, 2}
};
k2rt_exchange_view producer = 0, consumer = 0;
assert(exchange.borrow_buffer(ctx, buffer_id, &layout, &producer) == K2RT_OK);
assert(exchange.retain(ctx, producer, &consumer) == K2RT_OK);
assert(exchange.release(ctx, &producer) == K2RT_OK);
assert(buffer.release(ctx, &buffer_id) == K2RT_OK);

k2rt_exchange_info_v1 info;
assert(exchange.info(ctx, consumer, &info) == K2RT_OK);
assert(info.span_offset == 4 && info.span_bytes == 23);
assert(exchange.release(ctx, &consumer) == K2RT_OK);
~~~

交接只增加存储引用。最后一个 token 归还以前，原 buffer 槽或池区间继续占用，关闭 owner 返回 K2RT_BUSY。等待失败时，在途 owner 和 token 保留，调用方可通过 stats.state 和原 query/drain 跟踪，确认排空以后归还 token。托管写入按整个 buffer 或 lease 检查别名。

支持最多八维、标量、空张量、零步长和负步长。类型字节宽度、活跃轴对齐和地址跨度均受检。info 可在繁忙或故障期间读取元数据。with_address 只在健康空闲的普通 owner 上向可信同步回调借出设备地址。旧版裸地址与回调地址均在适配器信任边界内，适配器须避免外部别名写入及任何可能越过回调结束点的操作。计算提供者 owner 上可交换 opaque token 和元数据，地址回调返回 K2RT_UNSUPPORTED。跨 owner、跨线程、跨进程及外部设备指针导入均无协商路径。

## 无设备复验

Linux x86-64，Rust/Cargo 1.85+ 与 GCC。[verify.sh](verify.sh) 构建候选和冻结的上一版源码，运行两种 Rust feature 组合、ELF C 客户端以及 ABI 符号和依赖检查。mock 只用进程内 RAM 验证消费者访问同一存储，模拟设备地址由 mock 翻译。

~~~sh
mkdir -p "$OUT"
bash runtime/sdk/verify.sh "$PREVIOUS_SOURCE" "$OUT"
~~~

单独构建并运行当前 C 客户端。

~~~sh
cargo build --release --locked --offline
cc -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared -Iinclude \
    runtime/sdk/mock.c -o /tmp/libk2rt_sdk_mock.so
cc -std=c11 -O2 -Wall -Wextra -Werror -pthread -Iinclude \
    runtime/sdk/exchange_client.c -L/tmp -lk2rt_sdk_mock -Ltarget/release -lk2rt \
    -o /tmp/k2rt_exchange_client
LD_LIBRARY_PATH="$PWD/target/release:/tmp" /tmp/k2rt_exchange_client
~~~

[当前客户端](exchange_client.c)覆盖两 PD 模拟地址相同、四线程错误所有者、原句柄先归还、分配与释放故障、等待隔离、池回收、托管写别名和单次尾等待。[旧版客户端](legacy_client.c)用旧公有头文件编译并链接，同一 ELF 在两套库上执行。
