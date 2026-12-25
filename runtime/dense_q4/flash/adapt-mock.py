# SPDX-License-Identifier: Apache-2.0
"""Reuse the original Dense mock and add observable Flash fence failures."""
from hashlib import sha256
from pathlib import Path
import sys

source, path=map(Path,sys.argv[1:])
raw=source.read_bytes()
if sha256(raw).hexdigest()!='012eb4246748ec84b66304440d4dacd4aef68c579c3976f1a7b351c1a98d0d9b':
    raise ValueError('original Dense contract test drift')
text=raw.decode().replace('\r\n','\n')
for before,after in [
    ('#include "k2rt_dense_q4.h"','#include "k2rt_dense_q4.h"\n#include "k2rt_flash.h"'),
    ('bool bad_alloc_once = false,', 'bool flash_pending = false;\nint waits_until_error = 0;\nbool bad_alloc_once = false,'),
    ('    if (!stream) ++waiting;', '''    if (!stream) {
        if (waits_until_error && !--waits_until_error) return 78;
        ++waiting;
        flash_pending = false;
    }'''),
    ('int main() {','static void dense_contract_test() {'),
]:
    if text.count(before)!=1:
        raise ValueError('original mock hook changed')
    text=text.replace(before,after)
path.write_text(text+'\n#include "direct-test.inc"\n',encoding='utf-8')
