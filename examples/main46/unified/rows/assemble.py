# SPDX-License-Identifier: Apache-2.0
"""Compose HC rows with the published HC40 and optional prefill128 layers."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def run(script,*args):
    subprocess.run([sys.executable,"-IB",str(script),*map(str,args)],check=True)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def graph(source,hc,prefill,direct):
    stage=source/"src"
    header=(stage/"moe-main41.h").read_bytes()
    if b"k2rt46_gdn_v1" not in header or b"k2rt46_top8_rows_v1" not in header:
        raise ValueError("expected wide routed and GDN graph")
    if b"k2rt46_hc_shared_host_v1" in header or (stage/"qsa_direct.inc").exists():
        raise ValueError("start from the pre-HC/QSA graph stage")
    direct_input=prefill.parents[1]
    for name in ("apply_direct.py","qsa_direct.inc","qsa_selector.hpp"):
        if digest(direct_input/name)!=digest(direct/name):
            raise ValueError("prefill128 base QSA mismatch: "+name)
    if "constexpr auto panel_rows=qsa46::rows, panel_slots=qsa46::slots;" not in (
            direct/"qsa_direct.inc").read_text(encoding="utf8"):
        raise ValueError("expected actual physical 32-slot QSA source")
    run(hc/"graph_overlay.py",source)
    run(prefill/"graph.py",source)
    run(HERE/"apply_rows.py","graph",stage)
    text=(stage/"qsa_direct.inc").read_text(encoding="utf8")
    if "K2RT46_QSA_DIRECT_WIDE" not in text or "panel_slots=qsa46::slots" not in text:
        raise ValueError("wide QSA switch or panel dimensions lost")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    g=sub.add_parser("graph")
    for name in ("source","hc","prefill","direct"):
        g.add_argument(name,type=Path)
    o=sub.add_parser("owner")
    o.add_argument("source",type=Path)
    a=p.parse_args()
    if a.mode=="graph":
        graph(a.source.resolve(),a.hc.resolve(),a.prefill.resolve(),a.direct.resolve())
    else:
        run(HERE/"apply_rows.py","owner",a.source.resolve())


if __name__=="__main__":
    main()
