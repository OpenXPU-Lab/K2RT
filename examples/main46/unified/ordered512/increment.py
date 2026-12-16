# SPDX-License-Identifier: Apache-2.0
"""Compose the published ordered QSA owner and panel512 retained-tile overlays."""

from pathlib import Path
import importlib.util


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def owner(files,publication,retained_stage):
    publication=Path(publication)
    ordered=module("published_qsa_chain",publication/"examples/main46/unified/ordered_qsa.py")
    lower=module("published_qsa_retained_stage",Path(retained_stage))
    sources=dict(files)
    for name in ("qsa_owner.inc","resident.cpp"):
        if not isinstance(sources[name],bytes):
            sources[name]=Path(sources[name]).read_bytes()
    ordered.owner(sources,publication)
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        source=Path(directory)
        for name in ("qsa_owner.inc","resident.cpp"):
            (source/name).write_bytes(sources[name])
        lower.owner(source)
        for name in ("qsa_owner.inc","resident.cpp"):
            sources[name]=(source/name).read_bytes()
    return sources


def account_source(path):
    """Build a standalone verifier, retaining ordinary graph records unchanged."""
    text=Path(path).read_text(encoding="utf-8-sig")
    anchor='if __name__=="__main__":'
    if text.count(anchor)!=1:
        raise ValueError("panel512 account entry")
    return text.replace(anchor,r"""
PANEL_ORDER = re.compile(r"^K46 ordered_qsa panel=(\d+) launches=3 waits=1$")
BASE_EVENTS = events


def events(log,stream):
    rows=BASE_EVENTS(log,stream)
    group=0
    issued=0
    expected=0
    for line in log.splitlines():
        if line.startswith("K46 ordered_qsa "):
            item=PANEL_ORDER.fullmatch(line)
            issued+=1
            if not item or int(item[1])!=issued:
                raise ValueError("QSA one-wait owner receipt or serial order")
        elif line.startswith("K46 qsa_direct_multi "):
            row=rows[group]
            expected+=row["panels"]
            if issued!=expected:
                raise ValueError("QSA owner panels do not match graph callback")
            row["waits"]=row["panels"]
            group+=1
    if group!=len(rows) or issued!=sum(row["panels"] for row in rows):
        raise ValueError("truncated or stray ordered QSA owner receipt")
    return rows


"""+anchor)
