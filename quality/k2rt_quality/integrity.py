# SPDX-License-Identifier: Apache-2.0
"""Byte-level checks for externally committed artifacts."""
import hashlib
import json
import re

def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate " + key)
        out[key] = value
    return out


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(x):
    require(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
            and x != "0"*64, "invalid sha256")


def canon(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def blob(path,pin,n):
    digest(pin)
    require(path.is_file() and not path.is_symlink(),"file")
    with path.open("rb") as f:
        data=f.read(n+1)
    require(len(data)==n and sha(data)==pin,"size or digest")
    return data


def document(path,pin):
    digest(pin)
    require(path.is_file() and not path.is_symlink(),"document")
    with path.open("rb") as f:
        data=f.read(1<<20)
    require(len(data)<1<<20 and sha(data)==pin,"document pin")
    obj=json.loads(data,object_pairs_hook=unique)
    canon(obj)
    return obj


def subset(actual,expected):
    require(canon({k:actual[k] for k in expected})==canon(expected),"metadata")
