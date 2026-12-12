"""Regression tests for layout, unsupported precision and initializer overrides."""
import unittest
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh
from convert import convert


def model(m=32, k=128, n=128, val=-11, zero=0, dtype=T.INT8):
    x=h.make_tensor_value_info("X", dtype, [m,k])
    y=h.make_tensor_value_info("Y", T.INT32, [m,n])
    b=np.arange(k*n,dtype=np.int32).reshape(k,n)%11
    b[0,min(n-1,1)]=val
    weights=nh.from_array(b.astype(np.int8),"W")
    z=nh.from_array(np.array(zero, np.int8),"zero")
    graph=h.make_graph([h.make_node("MatMulInteger",["X","W","zero","zero"],["Y"])],
                       "dense",[x],[y],[weights,z])
    return h.make_model(graph,opset_imports=[h.make_opsetid("",17)],ir_version=10)


class TestConvert(unittest.TestCase):
    def test_supported(self):
        for dims in ((32,128,128),(128,1024,1024)):
            orig=model(*dims)
            before=orig.SerializeToString()
            new=convert(orig,1)
            onnx.checker.check_model(new)
            self.assertEqual(orig.SerializeToString(),before)
            self.assertEqual(new.graph.node[0].domain,"org.openxpu.k2rt.pool")
            self.assertEqual(list(new.graph.node[0].input),["X","W"])
            self.assertEqual(nh.to_array(new.graph.initializer[0])[0,1],-11)

    def test_reject_unproven(self):
        for candidate in [model(zero=1),model(val=-128),model(k=2048),model(m=1),
                          model(n=1),model(m=None),model(dtype=T.UINT8)]:
            with self.assertRaises(ValueError):
                convert(candidate,0)
        for name,shape in (("W",[128,128]),("zero",[])):
            candidate=model()
            candidate.graph.input.append(h.make_tensor_value_info(name,T.INT8,shape))
            with self.assertRaises(ValueError):
                convert(candidate,1)
        with self.assertRaises(ValueError):
            convert(model(),2)

    def test_omitted_zero_points_and_shared_initializer(self):
        orig=model()
        del orig.graph.node[0].input[2:]
        orig.graph.output.append(h.make_tensor_value_info("zero",T.INT8,[]))
        dst=convert(orig,0)
        self.assertEqual(len(dst.graph.initializer),2)
        self.assertEqual(dst.graph.output[1].name,"zero")


if __name__=="__main__":
    unittest.main()
