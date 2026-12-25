# SPDX-License-Identifier: Apache-2.0
"""Static single-sequence KV and Flash59 lowering. No state mutation or device calls."""

from dataclasses import asdict, dataclass
from struct import pack

from .kl1_attention import Flash, Tensor
from .kl1_flash59_native import CAPACITY, NativePlan, plan_native
from .portfolio import check, digest, pin, vector


VERSION = 'kl1-contiguous-kv60-v1'
WRITERS = {'f16-d2d': 2, 'f32-set-rows': 4}
NEG_INF = 0xff800000


@dataclass(frozen=True)
class KVLayout:
    edition: str
    layers: int
    capacity: int
    max_append: int
    dim: int
    heads: int
    kv_heads: int
    writer: str
    scale_bits: int

    def __post_init__(self):
        check(vector((self.layers,self.capacity,self.max_append,self.dim,self.heads,self.kv_heads),1)
              and type(self.edition) is str and self.edition in CAPACITY
              and self.capacity in CAPACITY[self.edition] and self.max_append<=129
              and (self.dim,self.heads,self.kv_heads) in ((128,16,2),(64,32,4))
              and type(self.writer) is str and self.writer in WRITERS,
              'KV layout, edition or writer')
        check(type(self.scale_bits) is int and 0<self.scale_bits<0x7f800000, 'positive finite session scale')
        check(self.root_bytes <= 1<<30, 'Dense root extent')

    @property
    def signature(self):
        return digest((VERSION,self))

    @property
    def row_bytes(self):
        return 2*self.kv_heads*self.dim

    @property
    def plane_bytes(self):
        return self.capacity*self.row_bytes

    @property
    def layer_bytes(self):
        return 2*self.plane_bytes

    @property
    def identity_offset(self):
        return self.layers*self.layer_bytes

    @property
    def identity_bytes(self):
        return self.capacity*4

    @property
    def mask_offset(self):
        return self.identity_offset+self.identity_bytes

    @property
    def mask_pitch(self):
        return self.capacity*8

    @property
    def root_bytes(self):
        return self.mask_offset+self.max_append*self.mask_pitch

    @property
    def guarded_root_bytes(self):
        # Existing Dense root_plan rounds to 256 B and adds two 256 B guards.
        return ((self.root_bytes+255)//256)*256+512

    def c_plan_fields(self):
        return dict(row_bytes=self.row_bytes,plane_bytes=self.plane_bytes,layer_bytes=self.layer_bytes,
                    index_offset=self.identity_offset,mask_offset=self.mask_offset,root_bytes=self.root_bytes,
                    reserved_bytes=self.guarded_root_bytes)

    def manifest(self):
        return dict(version=VERSION, spec=asdict(self), signature=self.signature,
                    row_bytes=self.row_bytes, plane_bytes=self.plane_bytes, layer_bytes=self.layer_bytes,
                    identity=dict(dtype='i32-le',offset=self.identity_offset,bytes=self.identity_bytes),
                    mask=dict(dtype='f32-le-bits',offset=self.mask_offset,row_pitch=self.mask_pitch,
                              rows=self.max_append,columns=2*self.capacity,
                              visible_bits=0,hidden_bits=NEG_INF),
                    root_bytes=self.root_bytes,guarded_root_bytes=self.guarded_root_bytes,
                    kv_zero_bytes=self.identity_offset,metadata_bytes=self.root_bytes-self.identity_offset,
                    initialization_bytes=self.root_bytes,hardware_grant=False)

    def identity_image(self):
        return pack('<'+str(self.capacity)+'i',*range(self.capacity))

    def mask_word(self, row, column):
        check(vector((row,column)) and row<self.max_append and column<2*self.capacity, 'mask template coordinate')
        return 0 if column<self.capacity+row else NEG_INF

    def mask_row_image(self, row):
        check(type(row) is int and 0<=row<self.max_append, 'mask template row')
        return bytes(4*(self.capacity+row))+pack('<I',NEG_INF)*(self.capacity-row)


@dataclass(frozen=True)
class Plane:
    view_offset: int
    write_offset: int
    write_bytes: int


@dataclass(frozen=True)
class Layer:
    index: int
    k: Plane
    v: Plane


@dataclass(frozen=True)
class Append:
    layout: KVLayout
    prefix: int
    rows: int
    physical_s: int
    model_epoch: int
    native: NativePlan
    signature: str

    @property
    def end(self):
        return self.prefix+self.rows

    @property
    def mask_column(self):
        return self.layout.capacity-1-self.prefix

    @property
    def mask_offset(self):
        return self.layout.mask_offset+4*self.mask_column

    @property
    def source_bytes(self):
        return self.rows*self.layout.kv_heads*self.layout.dim*WRITERS[self.layout.writer]

    def layer(self, index):
        check(type(index) is int and 0<=index<self.layout.layers, 'layer index')
        base = index*self.layout.layer_bytes
        offset = self.prefix*self.layout.row_bytes
        count = self.rows*self.layout.row_bytes
        return Layer(index,Plane(base,base+offset,count),
                     Plane(base+self.layout.plane_bytes,base+self.layout.plane_bytes+offset,count))

    def mask_word(self, row, key):
        check(vector((row,key)) and row<self.rows and key<self.physical_s, 'mask view coordinate')
        return self.layout.mask_word(row,self.mask_column+key)

    def step_fields(self, index):
        self.layer(index)
        return dict(layer=index,position=self.prefix,rows=self.rows,model_epoch=self.model_epoch)

    def manifest(self):
        layout = self.layout
        (_,k,v,mask,_) = self.native.layouts
        word = WRITERS[layout.writer]
        # The descriptor's axes are D, M, HK; physical storage is still [M][HK][D].
        source_ne = (layout.dim,self.rows,layout.kv_heads,1)
        source_nb = (word,word*layout.dim*layout.kv_heads,word*layout.dim,self.source_bytes)
        indexes = None if layout.writer=='f16-d2d' else dict(dtype='i32-le',
                   offset=layout.identity_offset+4*self.prefix,bytes=4*self.rows,uses_per_layer=2)
        return dict(version=VERSION,layout_signature=layout.signature,signature=self.signature,
                    flash_signature=self.native.signature,writer=layout.writer,prefix=self.prefix,rows=self.rows,
                    end=self.end,physical_s=self.physical_s,model_epoch=self.model_epoch,
                    source=dict(dtype='f16' if word==2 else 'f32',ne=source_ne,nb=source_nb,span_bytes=self.source_bytes),
                    indices=indexes,mask_offset=self.mask_offset,mask_column=self.mask_column,
                    flash_views=[asdict(x) for x in self.native.layouts],
                    layers=[asdict(self.layer(i)) for i in range(layout.layers)],
                    logical=dict(source_bytes_per_layer=2*self.source_bytes,
                                 kv_written_bytes_per_layer=2*self.rows*layout.row_bytes,
                                 source_bytes_all_layers=2*self.source_bytes*layout.layers,
                                 kv_written_bytes_all_layers=2*self.rows*layout.row_bytes*layout.layers,
                                 index_view_bytes_per_layer=0 if indexes is None else 2*indexes['bytes'],
                                 kv_view_span_bytes_per_layer=k.span_bytes+v.span_bytes,
                                 mask_view_shape_bytes=self.physical_s*self.rows*4,
                                 mask_visible_cells=self.rows*(2*self.prefix+self.rows+1)//2,
                                 mask_view_span_bytes=mask.span_bytes,
                                 root_guarded_bytes=layout.guarded_root_bytes,
                                 common_hbm_floor_per_flash=self.native.common_hbm_floor),
                    expected_flash_probe_per_layer=self.native.expected_probe(),hardware_grant=False)


def _epoch(value):
    return type(value) is int and 0<value<1<<64


def plan_append(layout, prefix, q, y, *, scale_bits, model_epoch, finite_values_proof, writer):
    """One geometry recipe for all layers; the caller supplies fresh Q/Y for each layer."""
    check(type(layout) is KVLayout and type(writer) is str and writer==layout.writer and type(prefix) is int and prefix>=0,
          'session writer or prefix')
    check(type(scale_bits) is int and scale_bits==layout.scale_bits and _epoch(model_epoch), 'session scale or model epoch')
    check(type(q) is type(y) is Tensor and pin(finite_values_proof), 'Q/Y or caller value evidence')
    dim,m,heads = q.shape
    check((dim,heads)==(layout.dim,layout.heads) and y.shape==(dim,heads,m) and
          1<=m<=layout.max_append and prefix+m<=layout.capacity, 'append geometry or capacity')
    s = ((prefix+m+255)//256)*256
    kv = Tensor(2,(dim,s,layout.kv_heads),(2,layout.row_bytes,2*dim))
    mask = Tensor(4,(s,m,1),(4,layout.mask_pitch,layout.mask_pitch*m))
    mask_column = layout.capacity-1-prefix
    check(0<=mask_column and 4*mask_column+mask.span()<=layout.root_bytes-layout.mask_offset,
          'mask view escapes template')
    # The mask proof commits to the exact mathematical view plus the separate caller value premise.
    mask_proof = digest((VERSION,'causal-prefix-mask',layout.signature,prefix,m,s,model_epoch,finite_values_proof))
    native = plan_native(Flash(q,kv,kv,mask,y,scale_bits,'row-kq',mask_proof),layout.edition)
    signature = digest((VERSION,'append',layout.signature,prefix,m,s,model_epoch,native.signature))
    return Append(layout,prefix,m,s,model_epoch,native,signature)


def plan_truncate(layout, prefix, keep, *, model_epoch):
    """Describe a retained prefix; no implicit clear, copy, commit or change of writer."""
    check(type(layout) is KVLayout and vector((prefix,keep)) and keep<prefix<=layout.capacity and _epoch(model_epoch),
          'truncate prefix')
    return dict(version=VERSION,layout_signature=layout.signature,prefix=prefix,keep=keep,model_epoch=model_epoch,
                physical_write_bytes=0,signature=digest((VERSION,'truncate',layout.signature,prefix,keep,model_epoch)),
                hardware_grant=False)
