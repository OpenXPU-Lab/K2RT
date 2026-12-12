"""Pinned one-pass host codec for cold loading. No activation or inference arithmetic."""
import ctypes as c
from dataclasses import replace
from io import BytesIO
from .harness import checked, require
from compiler.v04.q8_panel import PanelShape, packed_q8_chunks
from compiler.v04.q8_lanes import Projection


class Codec:
    def __init__(self, path, pin, family):
        checked(path,pin)
        self.profile = Projection(family)
        self.handle = c.CDLL(str(path.resolve()))
        self.fn = self.handle.k2rt_v04_pack_columns
        self.fn.argtypes = [c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_uint32,c.c_uint32,c.c_uint32]
        self.fn.restype = c.c_int
        # Test all code values and a multi-group/multi-tile stride before use.
        probe = PanelShape(64,384)
        raw = bytearray((bytes(range(256))*((probe.bytes+255)//256))[:probe.bytes])
        raw[1::34] = bytes([0x38])*(len(raw)//34)
        source = bytes(raw)
        panel = next(packed_q8_chunks(BytesIO(source),0,probe,len(raw)))[1]
        oracle = self.profile.pack(panel,probe)
        trial = c.create_string_buffer(len(oracle))
        require(self.apply(source,trial,probe.inputs,len(oracle))==0 and trial.raw==oracle,
                "native weight packing differs from reference")
        raw[1]=0x7c
        require(self.apply(bytes(raw),trial,probe.inputs,len(oracle))==-3, "nonfinite scale accepted")
        require(self.apply(source,trial,probe.inputs,len(oracle)-1)!=0, "truncated target accepted")

    def apply(self, data, buffer, k, size):
        if (not isinstance(data,bytes) or not isinstance(buffer,c.Array) or
                buffer._type_ not in (c.c_char, c.c_ubyte, c.c_byte) or type(size) is not int or
                not 0<size<=c.sizeof(buffer) or type(k) is not int or not 0<k<1<<32):
            raise ValueError("invalid host storage or overwide input")
        return self.fn(data,len(data),buffer,size,k,self.profile.group,int(self.profile.bfcode))

    def upload(self, native, source, start, plan, limit):
        shape = plan.shape
        ratio = 66 if self.profile.bfcode else 34
        target = plan.destination
        require(shape.inputs>0 and shape.outputs>0 and shape.inputs%128==0 and shape.outputs%32==0 and limit>0 and
                target.size == shape.bytes//34*ratio, "encoded payload mismatch")
        chunk = shape.group_bytes*max(1,limit//shape.group_bytes)
        buffer = c.create_string_buffer(min(chunk,shape.bytes)//34*ratio)
        source.seek(start)
        for offset in range(0,shape.bytes,chunk):
            count = min(chunk,shape.bytes-offset)
            payload = source.read(count)
            size = count//34*ratio
            require(len(payload)==count and self.apply(payload,buffer,shape.inputs,size)==0,
                    "truncated or invalid Q8 constant")
            dest = replace(target,offset=target.offset+offset//34*ratio,size=size)
            # Synchronous provider upload owns the buffer until completion.
            native.call("upload",native.session,*native.location(dest),buffer,size)
