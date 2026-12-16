# SPDX-License-Identifier: Apache-2.0
"""Apply HC40 and the sealed eight-row QSA graph to a public wide+GDN source stage."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
QSA="05b6cf58daaaa21a59047f7766771fa022d2539cfc03f0c3ab2cb5acb068098f"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("qsa_source",type=Path)
    a=p.parse_args()
    qsa=a.qsa_source.resolve(strict=True)
    if sha256((qsa/"SHA256SUMS").read_bytes()).hexdigest()!=QSA:
        raise ValueError("QSA public overlay identity")
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd=qsa,check=True)
    stage=a.source.resolve(strict=True)
    m=(stage/"src/moe-main41.h").read_bytes()
    if not all(x in m for x in (b"k2rt46_gdn_v1",b"k2rt46_top8_rows_v1")):
        raise ValueError("expected public MAIN46 wide and GDN graph stage")
    subprocess.run([sys.executable,"-IB",str(HERE/"graph_overlay.py"),str(stage)],check=True)
    subprocess.run([sys.executable,"-IB",str(qsa/"direct/apply_direct.py"),"graph",str(stage)],check=True)
    path=stage/"src/qsa_direct.inc"
    text=path.read_text(encoding="utf8")
    old='''    const auto *v=std::getenv("K2RT46_QSA_DIRECT_WIDE");
    return v && std::strcmp(v,"1")==0 ? 32 : qsa46::rows;'''
    if text.count(old)!=1:
        raise ValueError("QSA eight-row cap")
    path.write_bytes(text.replace(old,"    return qsa46::rows;").encode())
    print(sha256(path.read_bytes()).hexdigest(),path.name)


if __name__=="__main__":
    main()
