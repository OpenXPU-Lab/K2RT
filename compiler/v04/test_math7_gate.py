"""Host-only contract regressions for restored KL1 candidates."""
from dataclasses import replace
import unittest
from .commands import View
from tensor.kl1_math7.policy import ResidentPolicy,Problem
from tensor.kl1_vec7.static_gate import require_decoded,require_arms,require_image

class Gates(unittest.TestCase):
    def test_identity(self):
        p=Problem('matrix',1,(6,6,6),128,256,'board+sdk+compiler')
        policy=ResidentPolicy()
        def sample(delta,digest,route):
            return dict(output_sha256=digest,packed_calls=1,separate_calls=3,rc=0,
                        warm_pairs=[dict(packed_over_separate=delta, first=route)])
        a,b=sample(.7,"a","separate"),sample(.75,"b","packed")
        self.assertEqual(policy.observe(p,a,b),"packed")
        for mismatch in (replace(p,rows=(6,12)),replace(p,pd=0),replace(p,identity="changed"),
                         replace(p,precision="request-local"),replace(p,residency="cold")):
            self.assertIsNone(policy.lookup(mismatch))
        self.assertIsNone(policy.observe(p,a,sample(.97,"c","packed")))
        self.assertIsNone(policy.lookup(p))
        self.assertIsNone(policy.observe(p,a,a))
        with self.assertRaises(ValueError): policy.observe(p,a,dict(b,rc=4))
    def test_denied(self):
        with self.assertRaises(ValueError):require_arms(['vec','fix'])
        with self.assertRaises(ValueError):require_arms(['cluster'])
        with self.assertRaises(ValueError):require_image('3fc09d09b4e78c97ac1c6c7d53fda2e35c7391d76b59acbedb0dcb36ed69c979')
        with self.assertRaises(ValueError):require_decoded(bytes(8),'')
    def test_precision_floor(self):
        try: import numpy as np
        except ImportError: self.skipTest('needs NumPy')
        from examples.kl1_v04.matrix_codec import check_status
        meta=np.zeros(64,dtype='<f4')
        meta[:48]=1.0
        class Native:
            def download(self,view):return meta.tobytes()
        for exponent in (0,-100):
            meta[:16]=2.0**exponent
            self.assertEqual(check_status(Native(),[View(0,0,0,256)],6),256)
        for exponent in (-101,-103):
            meta[:16]=2.0**exponent
            with self.assertRaises(ArithmeticError):check_status(Native(),[View(0,0,0,256)],6)

if __name__=="__main__":unittest.main()
