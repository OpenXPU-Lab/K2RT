# SPDX-License-Identifier: Apache-2.0
"""Verify the published ordered-retained composition on caller-provided sources."""

import argparse
from pathlib import Path
import sys
from types import ModuleType

sys.path.insert(0,str(Path(__file__).resolve().parent))
from increment import account_source,owner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publication",type=Path)
    parser.add_argument("panel512",type=Path)
    parser.add_argument("base_owner",type=Path)
    a=parser.parse_args()
    names=("qsa_owner.inc","resident.cpp")
    base={name:(a.base_owner/name).read_bytes() for name in names}
    updated=owner(base,a.publication,a.panel512/"stage.py")
    assert set(updated)==set(names)|{"ordered_chain.h"}
    source=updated["qsa_owner.inc"].decode()
    for token in ("OrderedChain<3>", "after.launch_attempts-before.launch_attempts==3",
                  "after.waits-before.waits==1", "QSA retained input identity", "QSA probability range or mask",
                  "QSA probability mass", "QSA finite scores", "QSA finite Y"):
        assert token in source,token
    for name in ("QSA Y","QSA scores","QSA probabilities","QSA probability poison"):
        assert source.count(f'"{name}"')==base["qsa_owner.inc"].count(f'"{name}"'.encode())==1
    assert b"k2rt46_qsa_tile_v1" in updated["resident.cpp"]
    assert updated["ordered_chain.h"]==(a.publication/"native/kl1/ordered_chain.h").read_bytes()
    implementation=ModuleType("checker")
    exec(compile(account_source(a.panel512/"account.py"),"<panel512 ordered account>","exec"),implementation.__dict__)
    log="""K46 ordered_qsa panel=1 launches=3 waits=1
K46 ordered_qsa panel=2 launches=3 waits=1
K46 qsa_tile layer=3 rows=1 panels=2 retained=1
K46 qsa_direct_multi layer=3 rows=1 physical_keys=512 visible_peak=33 panels=2 launches=6 waits=6"""
    event,=implementation.events(log,True)
    assert (event["launches"],event["waits"],event["h2d"],event["d2h"])==(6,2,723712,327680)
    for corrupted in (log.replace("panel=2","panel=3"),log.replace("launches=3 waits=1","launches=3 waits=3",1)):
        try:
            implementation.events(corrupted,True)
        except ValueError:
            pass
        else:
            raise AssertionError("unverified ordered owner event")
    print("ordered owner composition, readbacks and actual wait ledger verified")


if __name__=="__main__":
    main()
