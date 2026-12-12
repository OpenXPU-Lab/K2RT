from contextlib import nullcontext
from pathlib import Path
import unittest
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from runtime.admission.compatibility import classify,historical_binding_allowed,policy
from tools.v02.stages import ReviewedController


class Window:
    def __init__(self,records):self.records=records
    def resolved_image_scopes(self,op):return self.records
    def exclusive_window(self,stage):return nullcontext(self)
    def admitted(self,*args):return True


class Gates(unittest.TestCase):
    def test_only_exact_historical_scopes(self):
        for digest,entry in policy()["images"].items():
            scope=entry.get("historical_route")
            with ReviewedController(Window([scope])).exclusive_window("C") as lease:
                self.assertEqual(lease.admitted("op",[digest]),bool(scope))
            if scope:
                for field,value in (("pd",1-scope["pd"]),("origin","unreviewed"),("pc",False)):
                    self.assertFalse(historical_binding_allowed(digest,dict(scope,**{field:value})))
        self.assertEqual(classify(b"arbitrary")["classification"],"unanalysable")
        for k in policy()["blocked_unknown"]:
            self.assertFalse(historical_binding_allowed(k,{}))
        with ReviewedController(Window([])).exclusive_window("C") as lease:
            self.assertFalse(lease.admitted("op",["f"*64]))


if __name__=="__main__":unittest.main()
