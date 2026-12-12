# SPDX-License-Identifier: Apache-2.0
import unittest

from .fabric9 import Access, Allocation, Copy, Identity
from .packet12 import Packet, coalesce, plan_packets


class PacketPlanTests(unittest.TestCase):
    def setUp(self):
        self.identity = Identity("card","driver","runtime")
        self.a = Allocation(self.identity,0,"HBM","owner","a",1<<20)
        self.b = Allocation(self.identity,1,"HBM","owner","b",1<<20)
        self.access = Access(self.identity,"owner","disabled",allow_edma=True,allow_host=True)

    def packet(self,start,route="edma",join=False,*,dest=None,size=4096):
        return Packet(Copy(self.a,self.b,start,start if dest is None else dest,size),route,join)

    def test_fixed_total_one_four_or_sixteen_packets_produce_the_same_whole_extent(self):
        for total in (65536,131072):
            for count in (1,4,16):
                parts = [self.packet(i*total//count,join=i < count-1,size=total//count) for i in range(count)]
                step, = plan_packets(parts,self.access,max_packet_bytes=total)
                self.assertEqual(step.copies,(Copy(self.a,self.b,0,0,total),))
                self.assertEqual(step.route,"edma")
                self.assertFalse(step.calibrated)

    def test_route_and_visible_completion_boundaries_are_preserved(self):
        cases = ([self.packet(0,join=False),self.packet(4096)],
                 [self.packet(0,join=True),self.packet(4096,"host")],
                 [self.packet(0,join=True),self.packet(8192)],
                 [self.packet(0,join=True),self.packet(4096,dest=8192)])
        for packets in cases:
            with self.subTest(packets=packets):
                self.assertEqual(coalesce(packets,self.access,max_packet_bytes=65536),tuple(packets))

    def test_maximum_packet_and_optional_performance_veto(self):
        packets = [self.packet(i*4096,join=True) for i in range(4)]
        cap = coalesce(packets,self.access,max_packet_bytes=8192)
        self.assertEqual([p.copy.size for p in cap],[8192,8192])
        self.assertTrue(all(p.join_next for p in cap))
        scored = coalesce(packets,self.access,max_packet_bytes=65536,prefer=lambda parts,whole: len(parts)==3)
        self.assertEqual([p.copy.size for p in scored],[12288,4096])
        self.assertEqual([p.copy.source_offset for p in scored],[0,12288])

    def test_mixed_identity_metadata_and_route_authorization_fail(self):
        forged = Allocation(self.identity,1,"L3","owner","b",1<<20)
        peer_of_other_card = Allocation(Identity("other","driver","runtime"),1,"HBM","owner","b",1<<20)
        for packets in ([self.packet(0),Packet(Copy(self.a,forged,4096,4096,4096),"edma")],
                        [Packet(Copy(self.a,peer_of_other_card,0,0,4096),"edma")],
                        [self.packet(0,"direct")],[self.packet(1)],[self.packet(0,size=3)]):
            with self.subTest(packets=packets),self.assertRaises(ValueError):
                coalesce(packets,self.access,max_packet_bytes=65536)
        with self.assertRaises(ValueError):
            coalesce([self.packet(0,size=8192)],self.access,max_packet_bytes=4096)

    def test_authorized_direct_needs_one_ack_per_result_and_preserves_direction(self):
        access = Access(self.identity,"owner","enabled",allow_edma=True)
        a = self.packet(0,"direct",True)
        b = self.packet(4096,"direct")
        c = Packet(Copy(self.b,self.a,0,16384,8192),"direct")
        steps = plan_packets((a,b,c),access,max_packet_bytes=65536)
        self.assertEqual([s.requires_sse_acknowledgements for s in steps],[1,1])
        self.assertEqual([s.copies[0].source.pd for s in steps],[0,1])


if __name__ == "__main__":
    unittest.main()
