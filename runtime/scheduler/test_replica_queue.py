import threading
import unittest
from auto_queue import open_queue,placement
from resident_queue import ReplicaQueue

class TestQueue(unittest.TestCase):
    def setUp(self):
        self.profile=dict(version=1,backend="sdk",key="graph",requests=32,minimum_bytes=64,arms=[
            dict(domains=p,completed=[32] if len(p)==1 else [16,16],wall_ns=w) for p,w in
            (([0],100),([0,1],59),([0,1],62),([0],104))])

    def test_policy(self):
        def choose(cap=[64,64],requests=32,key="graph",steady=True):
            return placement(cap,64,requests,key,self.profile,steady)[0]
        self.assertEqual(choose(),(0,1));self.assertEqual(choose([63,64]),(1,))
        self.assertEqual(choose(requests=1),(0,));self.assertEqual(choose(steady=False),(0,))
        self.profile["arms"][2]["wall_ns"]=110
        self.assertEqual(choose(),(0,))
        with self.assertRaises(ValueError):choose(key="other")
        with self.assertRaises(MemoryError):choose([63,63])
        self.profile["backend"]="mock"
        with self.assertRaises(ValueError):choose()

    def test_failures(self):
        closed=[]
        class Lane:
            def __init__(self,pd):self.pd=pd;self.owner=threading.get_ident()
            def close(self):
                if self.owner!=threading.get_ident():raise RuntimeError("wrong owner")
                closed.append(self.pd)
            def run(self,x):
                if x==1:raise BufferError()
                return dict(value=x)
        def failed_create(pd):
            if pd:raise MemoryError()
            return Lane(0)
        with self.assertRaises(MemoryError):ReplicaQueue((0,1),failed_create)
        self.assertEqual(closed,[0])
        q,decision=open_queue(Lane,[64,64],64,32,"graph",self.profile,True)
        with self.assertRaises(BufferError):q.run([(0,),(1,),(2,)])
        with self.assertRaises(RuntimeError):q.run([(3,)])
        q.close();q.close();self.assertEqual(closed,[0,0,1])

if __name__=="__main__":unittest.main()
