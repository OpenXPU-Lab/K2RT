# KL1 控制器源码包

`controller.py` 只用 Python 3.10 及以上的标准库。源码目录可以来自无 Git 元数据的发行树。发布目录包含 35 个原 Python 文件、Stack 配方、384 镜像摘要表、`LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md` 和索引 `sources.json`。控制器包与设备运行包分开存放。构建器、核验工具、测试、归档、权重、运行账本及现场路径不会被递归打入。

## 独立审阅

在可信工具所在的源码树运行。以下变量分别指向待审源码、外部发布记录给出的 40 位小写十六进制来源标识、审阅目录中的新文件。

```sh
python -IB tools/kl1/controller.py manifest "$ROOT" "$SOURCE_REV" --out "$CANDIDATE"
```

工具从固定名单读取源码，统一 CRLF 为 LF。原始索引按键排序，保留分隔空格及无末尾换行的原格式。省略 `--out` 时标准输出为精确索引字节。工具从不查询 Git，来源标识由发布方独立确认。即便所有成员未变，更换来源标识也会改变整份摘要。

审阅者检查来源、程序和许可后，通过独立通道提供受信原始索引或其 SHA256。请勿把候选命令的输出直接当作批准。

## 装配和验收

Linux 装配使用 `renameat2(RENAME_NOREPLACE)` 原子发布新目录。输出父目录应位于支持该操作的文件系统。若容器的 Windows 挂载目录拒绝该操作，可先在容器内的 Linux 文件系统装配，导出后再用同一外部索引独立核验。不要用可覆盖已有目标的重命名替换该检查。

`OUT` 为源码树之外的新目录，父目录已存在。下面两种装配方式任选一种。通过外部受信原始索引装配时自动采用其来源标识。

```sh
python -IB tools/kl1/controller.py assemble "$ROOT" "$OUT" --manifest "$APPROVED_MANIFEST"
python -IB tools/kl1/controller.py verify "$OUT" --manifest "$APPROVED_MANIFEST"
```

若独立记录只给出了来源标识和原索引 SHA256，则从源码重算索引。

```sh
python -IB tools/kl1/controller.py assemble "$ROOT" "$OUT" --source "$SOURCE_REV" --sha256 "$APPROVED_SHA256"
python -IB tools/kl1/controller.py verify "$OUT" --sha256 "$APPROVED_SHA256"
```

同时提供索引和摘要时两者必须相符。受信文件须独立于被核目录。成功时输出来源标识、成员数和原始索引摘要。装配先核对内存快照，再复验同一文件系统中的暂存目录，最后以禁止替换的目录改名发布。支持 Windows 和提供 `renameat2(RENAME_NOREPLACE)` 的 Linux 主机，不支持此操作时保留既有目录并报错。校验发布物时按精确字节读取，拒绝缺件、多余目录、链接、缓存和改写的索引。

## 使用范围

`verify` 不执行待验模块。外层控制器应保持已验目录只读，并在干净的 `python -IB` 进程中将已验目录的绝对路径加入 `sys.path` 首位，导入 `frameworks.ggml.model.frontend`、`compiler.kl1_model_routes` 和 `runtime.reservations.reserve` 后核对实际导入位置。不要把工作树或其他版本的模块混入同一解释器。写入字节码、日志或数据库会破坏已验目录的完整性。

清单和 Stack 读取器使用同根的 `stack_profile`、`build_stack` 和 `images` 模块。旧调用者仍可按路径启动或读取这两个脚本。发现这些依赖在模块缓存中指向另一份源码时，调用会报错，调用方应以干净进程和已核验的目录重试。Python 若直接复用已缓存的入口本身，就不会再次执行模块初始化，因此仍须核验入口位置。模块来源检查不能替代外部批准的整份清单。

普通装配仍为 40 件。只有完整构建树的显式队列请求在三个来源文件全部通过原摘要校验后才导入队列脚本。普通控制器缺少这些文件时会拒绝队列请求。源码更新后需要独立核准新索引，旧包继续使用原索引。

本包面向普通短版和长版 Stack 的控制路径。历史实验回放、额外的 QKV 队列派生源码及现场驱动不在这 40 件内。二进制包、设备、模型输入、能力、独立批准、资源与退场证明仍由主控核验。源码校验成功不授予执行权限。

合并树内可运行 `python -IB tools/kl1/test_controller.py`。工具与待验源码分开存放时，测试也接受 `--root "$ROOT"`。仅对已信任的源码运行导入测试。
