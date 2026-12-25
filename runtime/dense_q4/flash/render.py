#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Expose the sealed Flash C table on the public Dense v1.2 host TU."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE={
    'dense_q4.cpp':'4e0daaefa674faa7a466ead3fe719420de8b2cbac1b9a3fd8cf1d9bd6847fc02',
    'exports.map':'35f9033524b6107addf67406f13893f5ec95399f9cb03b452322ae7ff60f1d15',
    'k2rt_dense_q4.h':'22627fe5ab51b51d4f7a93c183c7c7c19c84b91913b1fc23a90260e1a2150c53',
    'k2rt_model_q4.h':'12c73f8cbe725398c97d3f35a282cde485e3850bb7c7e60583e97414e8d3530f',
    'model-weight.inc':'695540b4baaef990198d7a67f22f595a0580e10c0cc39232893d5b1145e363ea',
}
FLASH={
    'k2rt_flash.h':'51d7d8568eda6f783798910ab79ba5d0d36caa1c07cd7874a66a012b700359cd',
    'flash59.inc':'516e6547fcdbfb9ee6d4d2b632b92677f5e5668460e5625520b95b9114dcc08a',
}


def pinned(root, manifest):
    files={}
    for name,pin in manifest.items():
        data=(root/name).read_bytes()
        if sha256(data).hexdigest()!=pin:
            raise ValueError('unreviewed '+name)
        files[name]=data
    return files


def edit(s,a,b):
    if s.count(a)!=1:
        raise ValueError('Dense hook drift: '+a)
    return s.replace(a,b)


def render(root, flash, output):
    files=pinned(root/'runtime/dense_q4',BASE)
    if flash is None:
        # Dual-width public header and consumer used by the Stack owner.
        files.update(pinned(root / "include", {
            "k2rt_flash.h": "0c4bf5b02e990027e0a8aa0b2d49285b90682b41c311b3ef760aefb3372deb33",
        }))
        files.update(pinned(HERE, {
            "flash59.inc": "b6bf4ddf70b10aaac22c267730cc1af83cf433d00642d1bc89e0511db48a2c1d",
        }))
    else:
        # Explicit legacy input for reproducing earlier direct builds only.
        files.update(pinned(flash,FLASH))
    src=files['dense_q4.cpp'].decode().replace('\r\n','\n')
    src=edit(src,'#include "k2rt_dense_q4.h"','#include "k2rt_dense_q4.h"\n#include "k2rt_flash.h"')
    src=edit(src,'    bool produced = false;\n};', '''    bool produced = false;
    k2rt_dense_q4 *flash59_next = nullptr;
    uint64_t flash59_generation = 0;
    std::unique_ptr<kunlun::Kernel> flash59_kernel;
    k2rt_flash_stats_v1 flash59_stats{};
};''')
    src=edit(src,'namespace {\nbool owns(', 'namespace {\n#include "flash-context.inc"\n\nbool owns(')
    src=edit(src,'    if (status) failure(ctx.get(), status);\n    *out = ctx.release();',
             '    if (status) failure(ctx.get(), status);\n    else if (device_only) flash59_attach(ctx.get());\n    *out = ctx.release();')
    src=edit(src,'    // Prove completion before releasing library scratch or retiring any lease.',
             '''    // Prove completion before releasing library scratch or retiring any lease.
    // From here onward the handle can finish Dense cleanup, even if a later
    // step fails, but it can no longer admit Flash operations.
    flash59_detach(ctx);
    ctx->flash59_kernel.reset();''')
    src=edit(src,'#include "model-weight.inc"','#include "model-weight.inc"\n#include "flash59.inc"')
    files['dense_q4.cpp']=src.encode()
    files['exports.map']+=b'\nK2RT_FLASH_1.0 {\n    global: k2rt_flash_get_api;\n} K2RT_DENSE_Q4_1.0;\n'
    files['flash-context.inc']=(HERE/'flash-context.inc').read_bytes()
    output.mkdir()
    for name,data in files.items():
        (output/name).write_bytes(data)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('root','flash','output'):
        cli.add_argument(key, type=Path, nargs="?" if key == "flash" else None)
    args=cli.parse_args()
    render(args.root,args.flash,args.output)
