"""Offline staged review. There is no physical backend or maintenance-window switch in this CLI."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from runtime.admission.compatibility import historical_binding_allowed
from tools.v01 import acceptance


class ReviewedController:
    """Require the controller's resolved origin and invocation scope for each image."""
    def __init__(self,controller):
        self.controller=controller

    @contextmanager
    def exclusive_window(self,stage):
        with self.controller.exclusive_window(stage) as lease:
            class Envelope:
                def __getattr__(self,key):
                    return getattr(lease,key)

                def admitted(self,op,identities):
                    if identities:
                        scopes=lease.resolved_image_scopes(op)
                        if not isinstance(scopes,(list,tuple)) or len(scopes)!=len(identities):
                            return False
                        if not all(historical_binding_allowed(key,scope) for key,scope in zip(identities,scopes)):
                            return False
                    return lease.admitted(op,identities)
            yield Envelope()


def drive(stage,controller):
    return acceptance.drive(stage,ReviewedController(controller))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=acceptance.STAGES);p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    if args.execute:
        p.exit(3,"HOLD. No device controller in this package; use k2rt-v02-check for Stage A.\n")
    print(json.dumps(acceptance.plan(args.stage),indent=2))
