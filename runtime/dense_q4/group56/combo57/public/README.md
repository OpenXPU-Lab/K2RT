# MAIN57 组合增量

用途为在同一份 ELF 上分别检验 PP57、FFN57 live 与 KV57。首选 PD0，沿用 56d 的 Dense 1.2 工作区、模型权重登记、Rust 根区、图生命周期和设备队列。新策略默认全关。构建不带 SDK、模型、私有控制器、二进制或设备授权。Common 装配脚本沿用 MIT，其余增量为 Apache-2.0。保留父件 public/LICENSE.kunlun、graph/public/LICENSE 和原作者 notices。

## 可复建输入

在隔离、只读输入的 Linux 工具链中，按顺序核下列源码包后解入同一空父目录。base 指向解出的 group56。三个子图复用原件，未再复制已有 CL 或模型前端。上游工具链和仓库来源按各父件 README。校验 combo57 的清单须在 base 内执行。

    355a3e727b7f27d22a3cf6e59648688b608360152c1b8a70aa49d78d8f3fe4d0  group56-source.tar.gz
    ab05d0f86c83b826b68035d5a613a044cacdf47abd26aed537ee25fe4a5e9aff  roots56-source.tar.gz
    315bb8defce5c127fc93b5f55209c851a53e5700e0c9bfee9ed5d4c1efd42583  ffn57-source.tar.gz
    884b5b660336831b21d3932731e391681f1ad3b3058b4758fa1e193423dbf3ca  pp57-source.tar.gz
    6601894adb51668265c253c4aad98a3aa35da3b0844b46b834102390c0899494  kv57-source.tar.gz
    b4dba186e1a8003c8e5591c054c152f5c927ee2e3c57f89ab7f769aa8a8fc204  whole57-source.tar.gz

    (cd "$base" && sha256sum -c SHA256SUMS.combo57)
    d="$base/combo57/public"
    f="$base/ffn57/public"
    p="$base/pp57/public"
    bash "$d/build.sh" "$f" "$base/kv57/public" "$base/whole57/public" "$base" "$libsrc" "$fixed" "$auto54" "$evo55" "$common"

common、out 指不同的独立空目录。使用父版私有 kl **副本**，将 common/a/k200.h 与 common/a/libkunlunk200.so 分别置于 include/kunlun/k200.h 与 lib/libkunlunk200.so.0.7.22，保持 libkunlunk200.so 和 .so.0 两个原 symlink 指向该唯一文件。仅使用修复的 374 件。不得替换系统库。

    bash "$d/graph.sh" "$p" "$f" "$base" "$k2rt" "$kl" "$layer56" "$project" "$queue" "$duo_include" "$front_tar" "$out" d "$layer56b" "$layer56c" "$layer56d"
    bash "$d/test.sh" "$base" "$k2rt" "$out" "$original_ggml_kunlun" "$f" "$p"
    python3 -IB "$d/test.py" "$f" "$p"

graph.sh 用 CMake 工具链参数将断言中的编译路径映射到初次合格构建的前缀。该字符串仅保留诊断身份，无需创建该路径。原始未固定路径的第二个全新构建差异仅为 17 个目录字符串和 GNU build-id。固定后独立全新构建逐字一致。Common 双编、Dense 双编、前端重复编译、版本化符号及重定位通过。对于不同编译器或新源码产生的不同 SHA 必须重新独立验收。

## 装载与四件身份

bundle.py PINS 是本轮精确 SHA。依赖库仍需由主控核验。setdir 必须是新目录。实际应用与加载检查使用同一搜索顺序，保留原版 libggml-base、XRE 与 XDNN。只在可信本地构建上执行 ldd。映射检查应在原主控抓取同进程的 maps 后于相同文件命名空间中执行，退场前保留文件及 inode。拒绝同名不同文件、已删除映射和缺失依赖。该检查不负责识别任意改名的未知库，仍需要主控完整的身份和进程门。

    python3 -IB "$d/bundle.py" "$setdir" --stage "$out" "$common/a" "$layer56/out" --kernels "$fixed"
    LD_LIBRARY_PATH="$setdir:$deps" python3 -IB "$d/bundle.py" "$setdir" --ldd
    python3 -IB "$d/bundle.py" "$setdir" --maps "$maps"

组装只复制以下四件，不写原目录。

    8dc32efad94f13d304a4e063e0b3a9f663421ead5dfea720a7e876319eed036c  libggml-kunlun.so.0
    532fa8269821defdc2eb7c101179eeea5c5901a09d92c49149b885f2eae168b6  libk2rt_dense_q4.so
    ce6c0fd003b37182a755651ec7e44dafb561cebb6e4682395e99f783f81dbfb2  libkunlunk200.so.0
    0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f  libk2rt.so

## 逐项开关

每臂启动新进程。继承原 56d 主控身份、模型和完整环境。K2RT_KL1_GRAPH=1、K2RT_KL1_GROUP=duo，激活共享开启，使用原 V7 F32/Q4_0 和 PP W8 方案，禁止额外精度或快路径开关。先原图固定 KV OFF，再分别检查下列组合。

| arm | K2RT_KL1_PP57 | K2RT_KL1_FFN57 | K2RT_KL1_KV57 | K2RT_KL1_KV57_WHOLE |
|---|---|---|---|---|
| parent | 0 | 0 | 0 | 0 |
| pp | 1 | 0 | 0 | 0 |
| split | 0 | split-live | 0 | 0 |
| tail | 0 | tail-live | 0 | 0 |
| pp-split | 1 | split-live | 0 | 0 |
| pp-tail | 1 | tail-live | 0 | 0 |
| short | 0 | 0 | 1 | 0 |
| whole | 0 | 0 | 1 | 1 |

- 前端在同一图作用域先试严格相邻的单行 FFN，再试多行 PP 消费，最后原 GROUP56 与普通回退。M1 和多行接管互斥。PP 票据只在本图有效，按同一 X 的 base、偏移、长度、代次、owner、root 和 lease 核对，K/V 各一次，GU 第二个矩阵一次。V7 W8 一段两分量，沿用原提交与等待。
- FFN 以活跃读者和相邻数据流判定。仅允许同根已经用完的 X 供 H、已经用完的 X/G/U 供 Y。保留外部输入输出、仍活跃张量、工作区及权重不重叠检查。首发前可退，首发后失败不重试。先以 parent 对 split 验实际命中和死区复用，过门后才测 tail。原严格版 Mini 2065 个 unsafe 既不能证明原因，也不给 live 资格。三臂同物理发数，显式分支等数由 3h 到 h，h 为实际命中。不能据此推断整图提速。
- KV 使用原扫描增量与原 reducer。短、长形状各有独立组件准入。新增镜像的 .bin 与 .entry 只在组件过门后加入新建的修复目录副本，使用 bundle.py SET --kernels DIR --visible 逐件校验，指定 KUNLUN_KERNEL_DIR。KV 对照软开关两侧都保留同一 376 件。仅支持同步、单批单广播、有限 KV、有限或负无穷 mask。按父查询块并集排除不可见行。短形状为 M1…128，父版七档含 129 和 512，须使用长形状并开启 KUNLUN_LARGE_PP=1。每层每次父调用一对扫描和归约。长形状按原 128 行切分，不改每片 QK/PV，在同次调用内共享峰值。跨 graph 或 ubatch 重分块不在保证范围。继承原 KV 父包独立同输入组件及回滚验收，先检查 kv57/public/gate.py 的 basic 七对与 whole57/public/verify.py 的长形状，再用相同 KV 合同复测上表前六臂。不能把回滚纠错要求改成与已知错误输出相同。

## 计数与信封

audit.py 用于父版 joint56 的单次 PP、末行 gather、teacher 整图。每个 case 要求一次未拆的 PP 与 steps−1 个解码调用。Mini 与 Tiny 使用实测父图信封，分别预期 875 与 195 个 PP 转移。其他批策略、Llama2 K4096 或缺权重所有权不套用此门。保留既有物理队列、模型及完整输入输出、无旁路、异常锁死与退场门。用原始行复核前端计数。原 GROUP56 独立 proof 不认识新分支，在启用时使用下列附加门，不将规格化后的计数写回主控原件。

    import runpy
    mod = runpy.run_path(str(d / "audit.py"))
    check = mod["Audit"](f, p)
    env_delta = mod["switches"](pp=True, mode="0", kv="off")
    # Controller starts a fresh process, records actual environment and raw log.
    result = check.review(record, lines, layers, scratch56, model56, mib=mib,
                          pp=True, mode="0", kv="off")
    # record now contains status with new counter lines and combo57.
    check.compare("pp", [parent, record], layers)
    check.compare("split", [parent, split], layers)
    check.compare("ffn", [parent, split, tail], layers)
    check.compare("ffn", [record, pp_split, pp_tail], layers, pp=True)

重放可使用 python3 -IB audit.py FFN_DIR PP_DIR 42 pp A.json B.json。轴为 pp、split 或 ffn。固定另一项用 --mode split-live、--mode tail-live 或 --pp。固定 KV 用 --kv whole 或 --kv short。父图和新图的同合同词表字、采样、NLL、物理发射、激活、权重、根区均需匹配。FFN 每次接管移走原 GU 两个投影与原普通 Down 一个投影，PP 每次接管移走一个 prepared_pp。所有分支共同满足

    Dense = ordinary_pp + ordinary_m1 + grouped + 3 * FFN_hits + PP_hits
    workspace_calls = Dense + prepared_pp + prepared_m1
    prepared_matmuls = 2 * kv_pairs + prepared_pp + prepared_m1 + PP_hits

## 已验证边界

本轮为离线验证。已用实际组合产物执行 RTLD_NOW、映射核对及旧 Dense 抢载、同名重复、已删除映射和多余镜像负控。宿主用同一渲染树分别跑 FFN 204 例（48 命中）、PP 54 接纳与 90 负控，另验混合开关设置、原始图序、版本化符号和 235 个合成拒绝场景。test.py 追加可选参数为含 joint56m.json 与 joint56t.json 的目录，仅读取原父图信封，在内存模拟新计数。未将模拟值写成实测。本轮没有组合实卡成绩或生产放行。
