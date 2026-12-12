import unittest
from roofline import workloads,estimate

class Ledgers(unittest.TestCase):
    def test_units_and_limiting_bounds(self):
        cases={w.name:w for w in workloads()}
        self.assertEqual(len(cases),15)
        for variant in ("s1","s2","split"):
            work=cases["gemv-pipeline-"+variant]
            self.assertEqual((work.payload_bytes,work.read_bytes,work.write_bytes),(64<<20,(64<<20)+65536,65536))
        a=estimate(cases["copy"],512)
        self.assertEqual(a["assumed_bytes"],128<<20)
        self.assertEqual(a["implied_payload_ceiling_GB_s"],256)
        m=estimate(cases["int8-gemm"],512,1)
        self.assertEqual(m["lower_bound_under_assumptions_us"],m["compute_only_us"])
        self.assertIsNone(m["device_time_us"])
        self.assertEqual(cases["gather"].read_bytes-cases["transpose"].read_bytes,65536*64)
        self.assertEqual(cases["read-findmax"].payload_bytes,cases["reduce"].payload_bytes)
        for x in (True,0,-1,None,float("inf"),float("nan")):
            with self.assertRaises(ValueError):estimate(cases["copy"],x)

if __name__=="__main__":unittest.main()
