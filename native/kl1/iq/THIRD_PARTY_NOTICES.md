# IQ host and Native17 source notices

K2RT
Copyright 2026 OpenXPU-Lab contributors

K2RT contributions follow the repository [Apache License 2.0](../../../LICENSE).
Retain its [NOTICE](../../../NOTICE), the [project third-party notices](../../../THIRD_PARTY_NOTICES.md)
and the component notices below. The original file headers are preserved,
including the combined Apache-2.0 AND MIT identifier in `host/wsd43.cpp`.
Some original K2RT sources have no individual SPDX line.

## Provenance of the source files

Paths in the first column refer to `examples/` at K2RT revision
`10c47a73670fbe693d826411caaf8d6cc9bbc75b`. The files in this table
keep the contents of the named source files.

| Original directory | Files and destination |
| --- | --- |
| `line5` | `host/{dot.hpp,host.cpp,stripe.hpp}`. The old entry points now include these files. |
| `main41/native/src` | `resident/{abi41.h,adapter.cpp,halfbound.cpp,halfbound.h,id18r.cpp,id18r.h,iq2s.cpp,iq3xxs.cpp,iq3xxs.h,k2rt41_iq2s.h,pack.cpp,pack.h}` |
| `main43/native/src` | `resident/{adapter.h,routed.h}` and `host/{wsd43.cpp,wsd43.h}` |
| `main45/native` | `resident/dispatch.h` |
| `main45/operators/moe` | `resident/moe45.h` |
| `main46/native` | `resident/{rows46.h,test_rows.cpp}` |

The original `main46/native/loaders.py` is now an entry point to
`resident/loaders.py`. The latter keeps the four image records and
padding checks and adds the shared runtime bundle verifier and writer.

Six additional files in `resident/` preserve the output of the original
`examples/main46/native/stage.py` and `integrate.py` build steps.
The inputs come from `examples/main45/native`, except for `moe45.cpp`
from `examples/main45/operators/moe` and the rows code from `examples/main46/native`.

| Output | Changes relative to the inputs |
| --- | --- |
| `plan.inc` | Update the pool sizes for entries 17 and 18. |
| `resident.cpp` | Add the rows interface, its checks and implementation. Use common WSD packing for Gate/Up and Down. |
| `dispatch.cpp`, `moe45.cpp` | Use the shared stream batch for submission and completion. |
| `q6.hpp` | Remove the inline packer and submit through the shared stream batch. |
| `owner.inc` | Use the common Q6_K layout, shard and packing functions. |

The [rebuild guide](resident/REBUILD.md) distinguishes the C++17 host
code, the staged Q414 headers and shared weight archive, and the authorized
provider, images and model inputs needed for execution. External libraries,
toolchains, weights and device images retain their own terms. Their names
and integrity digests in the source do not convey redistribution rights.

## ggml IQ3_S codebook

The packed grid in `host/wsd43.cpp` derives from `ggml-common.h` at
llama.cpp revision `792fcf4e7501972b595d3aeeb85153f9926f6aef`.
The original notice is also embedded in that file.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## W13

The W4 DS organization used by the companion MoE kernels follows the
W13 implementation in UnagiDojyou/kunlunK200_lib. Keep this notice with
both SDNN sources. The loader metadata identifies the original images.

```text
MIT License

Copyright (c) 2026 Deelon

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
