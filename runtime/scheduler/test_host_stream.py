from concurrent.futures import Future,ThreadPoolExecutor,TimeoutError
from threading import Event,get_ident
from unittest.mock import patch
import unittest
from host_stream import HostStream,ChainRequest,HeldOwner
from chain import ChainQueue,Stage,DomainBudget
from mock_chain import MockLane,BACKEND


class Owner:
    def __init__(self):self.thread=get_ident();self.results=[];self.closed=False
    def close(self):
        assert self.thread==get_ident()
        self.closed=True


class HostFIFO(unittest.TestCase):
    def test_interrupted_constructor_closes_owner(self):
        made=[]
        def create():
            made.append(Owner())
            return made[0]
        with patch.object(Future,"result",side_effect=KeyboardInterrupt),self.assertRaises(KeyboardInterrupt):
            HostStream(create,lambda owner,x:x)
        self.assertTrue(made[0].closed)

    def test_faulted_chain_owner_can_be_recovered_after_stream_exit(self):
        from chain import AmbiguousCompletion
        from struct import pack
        class Lane(MockLane):
            def drain_quarantine(self):
                self._own()
                return True
        def create():
            return ChainQueue((DomainBudget(512),DomainBudget(512,healthy=False)),
                              lambda pd:Lane(pd,512,fault="stage"),backend=BACKEND)
        stream=HostStream(create,ChainRequest.execute)
        request=ChainRequest.capture((Stage("stage",2,weight_bytes=4),),pack("<h",2),{"stage":pack("<hh",3,1)})
        ticket,=stream.submit_batch([request])
        with self.assertRaises(AmbiguousCompletion):ticket.wait(2)
        with self.assertRaises(HeldOwner) as held:stream.close(2)
        self.assertEqual(held.exception.owner.quarantined_domains,(0,))
        held.exception.owner.recover(0)
        self.assertEqual(held.exception.owner.quarantined_domains,())
        stream.close(2)

    def test_timeout_preserves_fifo_and_owner(self):
        started,gate=Event(),Event()
        def task(o,value):
            self.assertEqual(o.thread,get_ident())
            started.set()
            if not gate.wait(5):raise RuntimeError("test gate")
            o.results.append(value)
            return tuple(o.results)
        stream=HostStream(Owner,task,2)
        try:
            one,two=stream.submit_batch((4,5))
            self.assertTrue(started.wait(2))
            with self.assertRaises(TimeoutError):two.wait(.001)
            with self.assertRaises(BufferError):stream.submit_batch((6,))
            with self.assertRaises(TimeoutError):stream.close(.001)
            gate.set()
            self.assertEqual(two.wait(2),(4,5))
            self.assertEqual(one.wait(),(4,))
        finally:gate.set();stream.close()
        self.assertEqual(stream.stats()["completed"],2)
        self.assertIsNone(stream.stats()["device_event_ns"])

    def test_failure_skips_later_work(self):
        def fail(o,x):
            if x==2:raise ArithmeticError()
            return x
        stream=HostStream(Owner,fail,4)
        one,two,three=stream.submit_batch((1,2,3))
        self.assertEqual(one.wait(),1)
        with self.assertRaises(ArithmeticError):two.wait()
        with self.assertRaises(RuntimeError):three.wait()
        stream.close()
        self.assertEqual(stream.stats()["not_dispatched"],1)

    def test_concurrent_batches_and_late_close(self):
        stream=HostStream(Owner,lambda o,n:n,128)
        try:
            with ThreadPoolExecutor(4) as p:
                batches=list(p.map(lambda n:stream.submit_batch((n,n)),range(48)))
            for a,b in batches:self.assertEqual((a.sequence+1,a.wait()),(b.sequence,b.wait()))
            self.assertEqual(len({t.sequence for batch in batches for t in batch}),96)
        finally:stream.close()
        with self.assertRaises(RuntimeError):stream.submit_batch((1,))

    def test_chain_snapshot(self):
        from struct import pack
        def create():
            return ChainQueue((DomainBudget(4096),DomainBudget(4096)),lambda pd:MockLane(pd,4096),backend=BACKEND)
        weights={"one":pack("<2h",5,1)}
        req=ChainRequest.capture((Stage("one",4,weight_bytes=4),),pack("<2h",2,7),weights)
        weights.clear()
        stream=HostStream(create,ChainRequest.execute)
        try:
            ticket,=stream.submit_batch([req])
            actual,plan,receipt=ticket.wait(3)
            self.assertEqual(actual,pack("<2h",11,36))
            self.assertEqual(plan.domains,(0,))
            self.assertEqual(receipt["backend"],BACKEND)
        finally:stream.close()

if __name__=="__main__":unittest.main()
