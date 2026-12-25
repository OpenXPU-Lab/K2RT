# Common 程序集身份

先由持有部署资格的调用者独立校验只读目录。普通 Stack 必须通过 384 件入口。仅在复现不含 ROW 程序的对照组时指定 374 件，文件数不触发自动降级。

```sh
python3 -IB runtime/dense_q4/images.py "$SEALED_ROW_DIRECTORY"
python3 -IB runtime/dense_q4/images.py --comparison-374 "$SEALED_COMPARISON_DIRECTORY"
python3 -IB runtime/dense_q4/test_images.py
```

适配层可通过 `runpy.run_path` 取得 `inventory(count)` 生成按文件名查找的预期 SHA256，以及 `check_images(path, count)` 逐件核对并返回数量。两个函数的默认数量都是 384。传入含符号链接、额外文件或缺失入口的目录会失败。请在同一个只读部署边界内绑定检查与加载，防止校验后文件替换。工具不提供设备准入、装载证明、吞吐或精度依据。

## 来源与约束

- `images384.sha256` 是规范的摘要记录，按摘要和文件名整行排序并使用 LF。直接继承已核 V2 记录和早期三项大批归约修正，文件不包含镜像、SDK 或私有数据。
- 运行时基础 374 件为 `c8545016…`。M64 的 `kunlun-pp-flash-attn.bin` 必须是 `949a1daa…`。只在内存里将该摘要还原为 `b69784a3…` 以核对其余 373 件与原构建清单 `e6904473…` 一致。两种入口都拒绝旧程序。
- 384 件为 `a21c477d…`，在修正基础上增加可见集、槽位、逐行峰值、QK 和 PV 的五对二进制及入口。对新增二进制沿用 256 字节向上取整再加一页、合计不超过 16 KiB 的原装载门。
- 宿主 `libkunlunk200.so` 的 `5287d3c3…` 以及 XRE、XDNN 和头由构建入口另验。程序目录与宿主库各自绑定。镜像登记只代表内容身份，实际命中还需运行时回执。
