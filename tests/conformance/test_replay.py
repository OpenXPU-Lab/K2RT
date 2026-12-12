import struct
import unittest

import replay as r


class NumericalTests(unittest.TestCase):
    def test_signed_half_and_saturation(self):
        # x0=8 and shift=4 make odd W1 coefficients exact half-integers.
        x = bytes([8, 127]) + bytes(62)
        w1 = bytearray(4096)
        w1[0], w1[64], w1[129], w1[193] = 1, 255, 127, 128
        w2 = bytes([1, 2, 3, 4]) + bytes(2044)
        tmp, y = r.oracle(x, w1, bytes([4]*64), w2)
        self.assertEqual(tmp, bytes([1, 255, 127, 128]) + bytes(60))
        self.assertEqual(y, struct.pack('<i', -132) + bytes(124))

    def test_reject_size_and_scale(self):
        for n, shift in ((63,4),(64,3),(64,13)):
            with self.assertRaises(ValueError):
                r.oracle(bytes(n), bytes(4096), bytes([shift]*64), bytes(2048))


class EvidenceTests(unittest.TestCase):
    def test_issued_counters_not_interrupts(self):
        raw = b'\n'.join(f'tq{i}: state=NORMAL #all=0 #running=0\ntq{i} : NORMAL / 0 / 0 / {101+i} / 0 / 30 / 0'.encode() for i in range(8))
        self.assertEqual(r.issued(raw+b'\nTASK.name=\xff'),list(range(101,109)))
        for bad in (raw+raw, raw.replace(b'tq4 :',b'tq3 :'), raw.replace(b'/ 0 / 0 /',b'/ 0 / 1 /'), raw.replace(b'tq2:',b'tq8:')):
            with self.assertRaises(ValueError):
                r.issued(bad)

    def test_forbid_negative_queue_movement_even_if_net_total_matches(self):
        with self.assertRaises(ValueError):
            r.check_delta({'0':[0]*8,'1':[3,-1]+[0]*6},2)
        with self.assertRaises(ValueError):
            r.check_delta({'0':[1]+[0]*7,'1':[2]+[0]*7},2)

    def test_detect_copies_bad_offsets_and_cross_stream(self):
        ops = [('config',4,16,17),('arg',8,0,64),('arg',8,8,128),('arg',8,16,192),('launch',11,0,0),
               ('config',4,16,17),('arg',8,0,192),('arg',8,8,256),('arg',8,16,320),('launch',12,0,0),('wait',17,0,0)]
        self.assertEqual(r.chain(ops), [64,128,192,256,320])
        for i, new in [(5,('config',4,16,18)),(6,('arg',8,0,384)),(8,('arg',8,8,320)),(10,('wait',0,0,0)),(5,('H2D',64,64,0))]:
            with self.assertRaises(ValueError):
                r.chain(ops[:i] + [new] + ops[i+1:])
        with self.assertRaises(ValueError):
            r.chain(ops[:5]+[('D2H',128,320,0)]+ops[5:])

    def test_partial_and_unknown_are_not_clean(self):
        state = dict(route='hal', allocations=7, frees=7, launches=2, stream_waits=1, upload_waits=1, h2d_bytes=8000,
                     d2h_bytes=7232, primary=0, release_mask=0, consumed=1, channel=0, queues=1, views_released=5,
                     release_error=0, drain_error=0, ambiguous=0, guards=True, status=0, close_status=0,
                     pd=1, failed=0, allocated_mask=0, uploaded_mask=0, code_verified=False)
        r.check_state(state, 'hal', 1)
        for k, value in [('ambiguous',1),('frees',6),('queues',0),('guards',0),('release_mask',4),('release_error',82),('primary',79),('consumed',0),('channel',2)]:
            with self.assertRaises(ValueError):
                r.check_state(dict(state, **{k:value}), 'hal', 1)

    def test_zero_launch_code_audit_rejects_unpadded_extents(self):
        good = [('device',1,0,0),('create',16,0,0)]
        buffers = [(512,1024),(384,2048),(192,3072),(4288,4096),(192,9216),(2176,10240),(256,13312)]
        for n,p in buffers[:2]:
            good.extend([('alloc',n,p,0),('H2D',n,p,0)])
        for mode in ('alloc','H2D'):
            good.extend((mode,n,p,0) for n,p in buffers[2:])
        good.extend([('wait',0,0,0),('D2H',512,1024,0),('D2H',384,2048,0),
                     ('bind',1024,512,23),('bind',2048,384,24)])
        good.extend(('free',p,0,0) for n,p in reversed(buffers))
        good.append(('destroy',16,0,0))
        self.assertEqual(r.check_trace(good,0,True)['calls_to_launch'],0)
        for i, bad in [(5,('H2D',340,2048,0)),(18,('D2H',340,2048,0)),(20,('bind',2048,340,24)),
                       (20,('bind',2048,384,23)),(21,('launch',24,0,0))]:
            with self.assertRaises(ValueError):
                r.check_trace(good[:i]+[bad]+good[i+1:],0,True)


if __name__ == '__main__':
    unittest.main()
