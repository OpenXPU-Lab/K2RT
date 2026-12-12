# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for packed chains, mixed scheduling and row restoration."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from compiler.v04.commands import Operation, Wait, check_launch
from compiler.v04.dataflow import DYNAMIC, DYNAMIC_FAST, FAST, FIXED, RESTORE, Layer, compile_chain, encode_inputs
from compiler.v04.packed_graph import GUARD, join_streams
from compiler.v04.packed_math import pack_activation_codes, prepare_weights, reference_fp32
from runtime import dataflow
from tensor.kl1_bridge11.contract import A4, COMPACT, RELU, Shape, physical, reference


def weights(n=32, k=32, mode=16, scales=(1.0,), diagonal=False):
    raw = bytearray()
    for col in range(n):
        for group in range(k//32):
            raw += pack("<e", scales[group % len(scales)])
            values = [int(col == group*32 + index) if diagonal else (index % 5) - 2 for index in range(32)]
            if mode == 16:
                raw += bytes(code & 255 for code in values)
            else:
                raw += bytes((lo+8) | ((hi+8) << 4) for lo,hi in zip(values[:16],values[16:],strict=True))
    raw = bytes(raw)
    return prepare_weights(raw,n,k,mode), raw


def launches(stream):
    return stream.commands[:-1]


class CompilerDataflow(unittest.TestCase):
    def test_dynamic_metadata_restore_precedes_next_bridge_and_has_exact_spans(self):
        first,_ = weights(n=96,k=64,mode=18)
        mid,_ = weights(n=64,k=96,mode=19)
        last,_ = weights(n=17,k=64,mode=16)
        chain, = compile_chain((Layer(first,None,True),Layer(mid,3),Layer(last)),7,(0,),images=("fast",))
        main, dynamic, middle, restore, fast, final = launches(chain)
        self.assertEqual((dynamic.kernel,restore.kernel,fast.kernel),(DYNAMIC,RESTORE,FAST))
        self.assertEqual(dynamic.arguments[3:],(7,96,128,A4|COMPACT|RELU))
        self.assertEqual(restore.arguments[3:],(7,128))
        self.assertEqual(fast.arguments[3:],(7,64,128,3,COMPACT))
        self.assertEqual(main.arguments[3],dynamic.arguments[0])
        self.assertEqual(dynamic.arguments[1],middle.arguments[0])
        self.assertEqual(restore.arguments[:2],(middle.arguments[3],dynamic.arguments[2]))
        self.assertEqual(restore.arguments[2],fast.arguments[0])
        self.assertEqual(fast.arguments[1],final.arguments[0])
        self.assertEqual(dynamic.arguments[1].size,768)
        self.assertEqual(dynamic.arguments[2].size,448)
        self.assertEqual(restore.arguments[2].size,3584)
        self.assertEqual(fast.arguments[2].size,128)
        self.assertEqual(chain.outputs,[(final.arguments[3],0,7,128,17)])
        fast_chain, = compile_chain((Layer(first,None,True),Layer(mid,3),Layer(last)),7,(0,),
                                    images=("fast","dynamic_fast"))
        self.assertEqual(launches(fast_chain)[1].kernel,DYNAMIC_FAST)
        self.assertEqual(launches(fast_chain)[1].arguments,dynamic.arguments)
        self.assertEqual(dataflow.image_for(DYNAMIC_FAST),"dynamic_fast")

    def test_tree_shared_and_inexact_fallback_keep_distinct_operands_and_families(self):
        good,_ = weights(n=96,k=96,mode=19,scales=(0.125,0.25,0.375))
        shared,_ = weights(n=96,k=96,mode=19,scales=(0.125,))
        extreme,_ = weights(n=96,k=96,mode=19,scales=(65504.0,2**-24,65504.0))
        for w, offers, order, family in ((good,("tree",),2,"compact"),
                                         (shared,("tree","shared"),3,"shared"),
                                         (extreme,("tree","shared"),1,"compact"),
                                         (good,("shared",),1,"compact")):
            with self.subTest(offers=offers,order=order):
                st, = compile_chain((Layer(w),),3,(0,),images=offers)
                cmd, = launches(st)
                self.assertEqual(cmd.arguments[4:],(3,128,3,19,order))
                self.assertEqual(dataflow.image_for(cmd.kernel),family)
                scale = cmd.arguments[2]
                blob = st.regions[scale.allocation][1][scale.offset:scale.offset+scale.size]
                want = pack("<e",0.125)*96+pack("<e",1.0)*32 if order==3 else w.shards[0].scales
                self.assertEqual(blob,want)
                if order != 1:
                    for shape in ((3,128,3,16,order),(3,128,3,19,1)):
                        with self.assertRaises(ValueError):
                            cmd.kernel.pointer_spans(shape)

    def test_stripe_interleaves_owner_streams_and_preserves_tails_and_logical_order(self):
        first,_ = weights(n=96,k=128,mode=18)
        last,_ = weights(n=35,k=96,mode=19)
        layers = (Layer(first,3,True),Layer(last))
        a,b = compile_chain(layers,35,(1,0),strategy="stripe",images=("fast",))
        self.assertEqual([[(start,m) for _,start,m in s.inputs] for s in (a,b)],
                         [[(0,11),(23,12)],[(11,12)]])
        self.assertEqual([s.commands[-1] for s in (a,b)],[Wait(1),Wait(0)])
        joined = join_streams((a.commands,b.commands))
        self.assertEqual([c.owner for c in joined[:-2]],[1,0,1,0,1,0,1,1,1])
        self.assertEqual(joined[-2:],(Wait(1),Wait(0)))
        self.assertTrue(all(c.kernel == FAST for s in (a,b) for c in launches(s) if c.kernel in (FIXED,FAST)))
        self.assertTrue(all(n == 35 and stride == 128 for s in (a,b) for _,_,_,stride,n in s.outputs))
        codes = b"".join(bytes([4*i+g])*32 for i in range(35) for g in range(4))
        packed = encode_inputs((a,b),first,codes)
        self.assertEqual(len(packed),3)
        for blob, (start,m) in zip(packed,((0,11),(23,12),(11,12)),strict=True):
            self.assertEqual(blob,pack_activation_codes(codes[start*128:(start+m)*128],m,128,18,layout="compact").tiles[0].x)
            pitch = ((m+3)//4)*4 * 32
            for group in range(4):
                start_byte = pitch*group
                self.assertEqual(blob[start_byte:start_byte+m*32],
                                 b"".join(bytes([4*i+group])*32 for i in range(start,start+m)))
            self.assertFalse(any(blob[-(32-m)*32:]))

    def test_a4_packing_preserves_signed_nibbles_and_terminal_padding(self):
        first,_ = weights(n=19,k=64,mode=19)
        st, = compile_chain((Layer(first),),3,(0,))
        rows = [(-8,7),(0,-1),(-1,0)]
        raw = b"".join(pack("<2b",*a)*16+pack("<2b",*b)*16 for a,b in zip(rows,reversed(rows),strict=True))
        packed, = encode_inputs((st,),first,raw)
        a = b"".join(bytes(((lo&15)|((hi&15)<<4),))*16 for lo,hi in rows)
        b = b"".join(bytes(((lo&15)|((hi&15)<<4),))*16 for lo,hi in reversed(rows))
        self.assertEqual(packed,a+bytes(16)+b+bytes(29*16))
        with self.assertRaises(ValueError):
            encode_inputs((st,),first,b"\x08"+raw[1:])

    def test_fixed_small_and_host_control_have_same_edge_shapes(self):
        a,_ = weights(n=64,k=64,mode=16)
        b,_ = weights(n=17,k=64,mode=19)
        layers = (Layer(a,2),Layer(b))
        graph, = compile_chain(layers,5,(0,),images=("fast",))
        host, = compile_chain(layers,5,(0,),host_edges=True,images=("fast","shared","tree"))
        self.assertEqual(launches(graph)[1].kernel,FIXED)
        self.assertEqual(graph.edges,host.edges)
        self.assertEqual(len(launches(host)),2)
        self.assertEqual(host.records,[])
        self.assertEqual(host.edges[0][2].bits,4)

    def test_invalid_edge_geometry_raw_extents_and_abi(self):
        first,_ = weights(n=96,k=32)
        wrong_next,_ = weights(n=17,k=64)
        terminal,_ = weights(n=17,k=96)
        shard = first.shards[0]
        malformed = (replace(first,scale_dtype="f32"),replace(first,activation_scales=(0.5,)),
                     replace(first,shards=(replace(shard,column_start=1),)),
                     replace(first,shards=(replace(shard,kernel_n=192),)),
                     replace(first,shards=(replace(shard,w=shard.w[:-1]),)))
        for w in malformed:
            with self.subTest(w=w.scale_dtype),self.assertRaises(ValueError):
                compile_chain((Layer(w),),1,(0,))
        for layers, options in (((Layer(first,0),Layer(wrong_next)),{}),((Layer(first,None),Layer(terminal)),{"host_edges":True}),
                                ((Layer(first,True),Layer(terminal)),{}),((Layer(terminal,1),),{}),
                                ((Layer(terminal,0,True),),{})):
            with self.assertRaises(ValueError):
                compile_chain(layers,1,(0,),**options)
        for owners in ((),(0,0),(2,),(True,)):
            with self.assertRaises(ValueError):
                compile_chain((Layer(terminal),),1,owners)
        w,_ = weights(n=17,k=1024)
        with self.assertRaisesRegex(ValueError,"smaller batches"):
            compile_chain((Layer(w),),17,(0,1))
        st, = compile_chain((Layer(first),),2,(0,))
        for bad in (bytes(63),bytes(65),bytearray(64)):
            with self.assertRaises(ValueError):
                encode_inputs((st,),first,bad)
        cmd, = launches(st)
        capacities = {(v.owner,v.allocation):v.size for v,_,_ in st.regions}
        x,w,s,y,*shape = cmd.arguments
        for args in ((replace(x,owner=1),w,s,y,*shape),(x,w,replace(s,size=s.size-1),y,*shape),
                     (x,w,s,y,*shape[:3],True,1),(x,w,s,y,*shape[:-1],2)):
            with self.assertRaises(ValueError):
                check_launch(Operation(0,cmd.kernel.signature,args),cmd.kernel,capacities)

    def test_terminal_readers_reuse_only_compatible_edges(self):
        first,_ = weights(n=96,k=64,mode=16)
        main,_ = weights(n=19,k=96,mode=19)
        peer,_ = weights(n=131,k=96,mode=19)
        chain = (Layer(first,None),Layer(main))
        for reuse, edge_count in ((True,1),(False,2)):
            stream, = compile_chain(chain,5,(0,),images=("dynamic_fast",),peers=(peer,),reuse=reuse)
            work = launches(stream)
            bridges = [c for c in work if c.kernel == DYNAMIC_FAST]
            reductions = [c for c in work if c.kernel == RESTORE]
            self.assertEqual(len(bridges),edge_count)
            self.assertEqual(len(reductions),2)
            self.assertEqual([record.size for record in stream.records],[320]*edge_count)
            self.assertEqual([(m,n,logical) for _,_,m,n,logical in stream.outputs],[(5,128,19),(5,256,131)])
            self.assertEqual([c.arguments[1] for c in reductions],
                             [stream.records[0],stream.records[-1]])
            self.assertEqual(bridges[0].arguments[0],bridges[-1].arguments[0])
            self.assertEqual(bridges[0].arguments[1] == bridges[-1].arguments[1],reuse)
            projections = [c for c in work if c.kernel not in (DYNAMIC_FAST,RESTORE)]
            self.assertEqual([c.arguments[0] for c in projections[1:]],
                             [bridges[0].arguments[1],bridges[-1].arguments[1]])
        wrong_mode,_ = weights(n=19,k=96,mode=16)
        wrong_k,_ = weights(n=19,k=64,mode=19)
        for layers, peers, options in ((chain,(wrong_mode,),{}),(chain,(wrong_k,),{}),
                                       ((Layer(main),),(peer,),{}),(chain,(peer,),{"host_edges":True})):
            with self.assertRaises(ValueError):
                compile_chain(layers,1,(0,),peers=peers,**options)


class RuntimeRecords(unittest.TestCase):
    def test_fixed_status_and_poison(self):
        shape = physical((2,32,128,0,COMPACT))
        raw = pack("<256f",1.,-1.,*([0.]*254))
        self.assertEqual(dataflow.host_encode(raw,shape)[:2],b"\x01\xff")
        poison = pack("<I",0x7f800000)+raw[4:]
        with self.assertRaises(ArithmeticError):
            dataflow.host_encode(poison,shape)
        for record in (b"",bytes(63),bytes(65),b"\x01"+bytes(63)):
            with self.assertRaises(ArithmeticError):
                dataflow.check_record(record,shape)

    def test_dynamic_status_requires_complete_power_of_two_records(self):
        shape = physical((2,32,128,A4|COMPACT),"dynamic")
        valid = pack("<I",1)+bytes(60)+pack("<f",4)+bytes(60)
        dataflow.check_record(valid,shape)
        for record in (valid[:-1],valid+b"\0",pack("<f",1.5)+valid[4:],pack("<I",3)+valid[4:],
                       pack("<f",0)+valid[4:],pack("<I",0x7f800000)+valid[4:],valid[:4]+b"\x01"+valid[5:]):
            with self.assertRaises(ArithmeticError):
                dataflow.check_record(record,shape)


class MemoryReplay:
    """Minimal in-memory device model for chain preparation and two K32 projections."""

    def __init__(self, projections):
        self.weights = {packed.shards[0].w:(packed,raw) for packed,raw in projections}
        self.memory, self.bindings, self.prepared, self.io = {}, [], [], []
        self.session = None

    def open(self, grants):
        self.session = True
        self.owners = [g["pd"] for g in grants]

    def close(self):
        self.session = None
        return 0

    def stage(self, native, commands, regions, **options):
        for view, value, _ in regions:
            self.memory[view.owner,view.allocation] = bytearray(value)
        return commands, lambda x: x, {}

    def download(self, view):
        blob = self.memory[view.owner,view.allocation]
        return bytes(blob[view.offset:view.offset+view.size])

    def put(self, view, data):
        if len(data) != view.size:
            raise ValueError("memory replay endpoint extent")
        blob = self.memory[view.owner,view.allocation]
        blob[view.offset:view.offset+view.size] = data

    def bind(self, owner, kernel, identity, image, *, engine):
        self.bindings.append((owner,kernel.symbol,engine))
        if sha256(image).hexdigest() != identity["sha256"]:
            raise ValueError("memory replay image identity")

    def prevalidate(self, commands):
        self.prepared.append(commands)

    def project(self, args):
        a,w,_,y,m,n,g,mode,_ = args
        if g != 1:
            raise ValueError("memory replay fixture uses one K32 group")
        payload, stored = self.download(a), self.download(w)
        matrix, raw = self.weights[stored]
        if mode == 19:
            payload = bytes((q if q < 8 else q+240) for byte in payload[:16*m] for q in (byte&15,byte>>4))
        codes = payload[:32*m]
        dense = pack_activation_codes(codes,m,32,mode,layout="compact")
        ref = reference_fp32(dense,raw,matrix.n,mode)
        width = matrix.n*4
        self.put(y,b"".join(ref[i*width:(i+1)*width].ljust(n*4,b"\0") for i in range(m)))

    def cycle(self, native, commands, inputs, outputs):
        if commands not in self.prepared:
            raise ValueError("unprepared memory replay")
        self.io.append((len(inputs),len(outputs)))

        def run(values):
            for view,value in zip(inputs,values,strict=True):
                self.put(view,value)
            for cmd in commands:
                args = cmd.arguments if not isinstance(cmd,Wait) else ()
                if isinstance(cmd,Wait):
                    continue
                if cmd.kernel in (FIXED,FAST,DYNAMIC,DYNAMIC_FAST):
                    a,b,record,*scalars = args
                    shape = physical(scalars,"dynamic" if cmd.kernel in (DYNAMIC,DYNAMIC_FAST) else "fixed")
                    f32 = self.download(a)
                    raw = [unpack(f"<{shape.k}I",f32[i*shape.stride*4:(i*shape.stride+shape.k)*4])
                           for i in range(shape.m)]
                    packed,status = reference(shape,raw)
                    self.put(b,packed)
                    self.put(record,status)
                elif cmd.kernel == RESTORE:
                    y,record,out,m,n = args
                    status, flat = self.download(record), unpack(f"<{m*n}f",self.download(y))
                    factor = [unpack("<f",status[64*i:64*i+4])[0] for i in range(m)]
                    self.put(out,pack(f"<{m*n}f",*(value*factor[i//n] for i,value in enumerate(flat))))
                else:
                    self.project(args)
            return tuple(self.download(v) for v in outputs)

        return run


class RuntimeReplay(unittest.TestCase):
    def test_dynamic_restoration_with_changing_inputs_and_explicit_wait_policy(self):
        first = weights(n=32,mode=16,scales=(0.5,),diagonal=True)
        second = weights(n=3,mode=19,diagonal=True)
        grants = [{"ordinal":i,"pd":i,"pci":1} for i in range(2)]
        layers = (Layer(first[0],None),Layer(second[0]))
        images = {k:k.encode() for k in ("compact","dynamic","rowscale")}
        pins = {k:sha256(v).hexdigest() for k,v in images.items()}
        environment = {"K2RT_V04_ENABLE_SDNN":"1","K2RT_V04_RESIDENT_IMAGES":"1","K2RT_V04_MIXED_ENGINES":"1"}
        for execution, wait_count in (("resident",2),("fenced",8)):
            with self.subTest(execution=execution),TemporaryDirectory() as tmp:
                path = Path(tmp)/"dummy-provider"
                path.write_bytes(b"test")
                memory = MemoryReplay((first,second))
                with patch.dict(dataflow.os.environ,environment),patch.dict(dataflow.IMAGES,pins), \
                     patch.object(dataflow,"Native",return_value=memory),patch.object(dataflow,"stage",memory.stage), \
                     patch.object(dataflow,"GraphCycle",memory.cycle):
                    session = dataflow.ChainSession(path,sha256(b"test").hexdigest(),grants,images,layers,2,
                                                    strategy="stripe",execution=execution)
                    with session as s:
                        self.assertEqual(memory.owners,[0,1])
                        self.assertEqual(sum(isinstance(c,Wait) for c in s.commands),wait_count)
                        self.assertEqual(memory.io,[(2,4)])
                        self.assertEqual(sum(engine=="cl" for _,_,engine in memory.bindings),4)
                        for a,b in (((2,4,-2),(16,32,-16)),((-8,-4,12),(-32,16,8))):
                            codes = pack("<32b",*a,*([0]*29))+pack("<32b",*b,*([0]*29))
                            self.assertEqual(s.request(codes),pack("<6f",*(v/2 for v in (*a,*b))))
                            s.verify_storage()
                        view,_,_ = s.streams[0].regions[0]
                        memory.memory[view.owner,view.allocation][0] ^= 1
                        with self.assertRaises(RuntimeError):
                            s.verify_storage()
                        self.assertEqual(s.state,"failed")
                    self.assertIsNone(memory.session)

    def test_missing_or_substituted_kernel_is_rejected_before_open(self):
        w,_ = weights(n=32)
        rows = (Layer(w,None),Layer(w))
        grant = ({"ordinal":0,"pd":0,"pci":1},)
        compact,dynamic = b"compact",b"dynamic"
        pins = {k:sha256(v).hexdigest() for k,v in {"compact":compact,"dynamic":dynamic}.items()}
        with patch.dict(dataflow.IMAGES,pins),patch.object(dataflow,"Native") as provider:
            for fixture in ({"compact":compact,"dynamic":dynamic},
                            {"compact":compact,"dynamic":dynamic,"rowscale":compact}):
                with self.assertRaisesRegex(ValueError,"rowscale"):
                    dataflow.ChainSession("unused","unused",grant,fixture,rows,1)
            provider.assert_not_called()

    def test_dynamic_terminal_readers_return_independent_logical_tails(self):
        first = weights(n=32,mode=16,scales=(0.5,),diagonal=True)
        main = weights(n=3,mode=19,diagonal=True)
        peer = weights(n=131,mode=19,scales=(2.0,),diagonal=True)
        layers = (Layer(first[0],None),Layer(main[0]))
        grants = [{"ordinal":i,"pd":i,"pci":1} for i in range(2)]
        images = {k:k.encode() for k in ("compact","dynamic","rowscale")}
        pins = {k:sha256(v).hexdigest() for k,v in images.items()}
        environment = {"K2RT_V04_ENABLE_SDNN":"1","K2RT_V04_RESIDENT_IMAGES":"1","K2RT_V04_MIXED_ENGINES":"1"}
        logical = [tuple(v*(1 << (i % 4)) for v in (2,4,-2,0,2)) for i in range(35)]
        codes = b"".join(pack("<32b",*row,*([0]*27)) for row in logical)
        main_result = b"".join(pack("<3f",*(v/2 for v in row[:3])) for row in logical)
        peer_result = b"".join(pack("<131f",*row,*([0]*126)) for row in logical)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"dummy-provider"
            path.write_bytes(b"test")
            for reuse in (True,False):
                memory = MemoryReplay((first,main,peer))
                with patch.dict(dataflow.os.environ,environment),patch.dict(dataflow.IMAGES,pins), \
                     patch.object(dataflow,"Native",return_value=memory),patch.object(dataflow,"stage",memory.stage), \
                     patch.object(dataflow,"GraphCycle",memory.cycle):
                    session = dataflow.ChainSession(path,sha256(b"test").hexdigest(),grants,images,layers,35,
                                                    strategy="stripe",peers=(peer[0],),reuse=reuse)
                    with session as s:
                        self.assertEqual(memory.io,[(2,6 if reuse else 8)])
                        self.assertEqual(s.request(codes),(main_result,peer_result))
                        s.verify_storage()


if __name__ == "__main__":
    unittest.main()
