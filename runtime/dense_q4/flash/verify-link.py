# SPDX-License-Identifier: Apache-2.0
"""Bind the relocated direct DSO to the caller's exact provider files."""
from pathlib import Path
import re
import sys


def main():
    log,rust,common,xre,xdnn=map(Path,sys.argv[1:])
    found={}
    for name,loc in re.findall(r'^\s*(\S+) => (\S+) \(',log.read_text(encoding='utf-8'),re.M):
        if name in found:
            raise ValueError('duplicate runtime mapping '+name)
        found[name]=Path(loc).resolve(strict=True)
    paths={
        'libk2rt.so':rust,
        'libkunlunk200.so.0':common/'lib/libkunlunk200.so',
        'libxpurt.so.1':xre/'lib64/libxpurt.so.1',
        'libxpuapi.so':xdnn/'libxpuapi.so',
    }
    for name,p in paths.items():
        if found.get(name)!=p.resolve(strict=True):
            raise ValueError('unexpected direct provider '+name)
    print('PASS direct provider mappings for Rust, Common, XRE and XDNN')


if __name__=='__main__':
    main()
