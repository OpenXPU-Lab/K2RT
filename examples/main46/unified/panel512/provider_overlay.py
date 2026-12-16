# SPDX-License-Identifier: Apache-2.0
"""Pure provider assembly increment for the main controller."""

from hashlib import sha256
from pathlib import Path
import tempfile
from stage import owner


def stage(files, command, finalize):
    """Apply the overlay before the existing provider finalizer seals file pins."""
    result=dict(files)
    receipt={}
    names=("resident.cpp","qsa_owner.inc")
    with tempfile.TemporaryDirectory() as temporary:
        source=Path(temporary)
        for name in names:
            raw=result[name]
            if not isinstance(raw,bytes):
                raw=Path(raw).read_bytes()
            (source/name).write_bytes(raw)
            receipt[name]={"before":sha256(raw).hexdigest()}
        owner(source)
        for name in names:
            result[name]=(source/name).read_bytes()
            receipt[name]["after"]=sha256(result[name]).hexdigest()
    result,command=finalize(result,command)
    return result,command+' && nm -D --defined-only libk2rt41.so | grep -E " T k2rt46_qsa_tile_v1$"',receipt


def environment(stream):
    if type(stream) is not bool:
        raise ValueError("choose a matched control or retained tile arm")
    return {
        "K2RT46_QSA_DIRECT":"1",
        "K2RT46_QSA_DIRECT_WIDE":"1",
        "K2RT46_QSA_DIRECT_CHUNKS":"1",
        "K2RT46_QSA_DIRECT_512":"1",
        **({"K2RT46_QSA_TILE_STREAM":"1"} if stream else {}),
    }
