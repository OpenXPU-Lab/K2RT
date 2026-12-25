# SPDX-License-Identifier: Apache-2.0
"""MAIN63 wire checks in front of the existing read-only GGUF role index."""
from hashlib import sha256
from pathlib import Path

from .portfolio import check


U32, F32, BOOL, STRING, ARRAY = 4, 6, 7, 8, 9
REQUIRED = {
    'general.architecture': STRING,
    'general.file_type': U32,
    'tokenizer.ggml.tokens': ARRAY,
    'llama.block_count': U32,
    'llama.embedding_length': U32,
    'llama.feed_forward_length': U32,
    'llama.context_length': U32,
    'llama.attention.head_count': U32,
    'llama.attention.head_count_kv': U32,
    'llama.rope.dimension_count': U32,
    'llama.rope.freq_base': F32,
    'llama.attention.layer_norm_rms_epsilon': F32,
}
OPTIONAL = {
    'general.alignment': U32,
    'general.quantization_version': U32,
    'llama.vocab_size': U32,
    'llama.attention.key_length': U32,
    'llama.attention.value_length': U32,
    'llama.expert_count': U32,
    'llama.expert_used_count': U32,
    'llama.attention.scale': F32,
    'llama.embedding_scale': F32,
    'llama.residual_scale': F32,
    'llama.logit_scale': F32,
    'llama.use_parallel_residual': BOOL,
    'llama.rope.scaling.original_context_length': U32,
    'llama.rope.scaling.factor': F32,
    'llama.rope.scale_linear': F32,
    'llama.rope.scaling.alpha': F32,
    'llama.rope.scaling.attn_factor': F32,
    'llama.rope.scaling.finetuned': BOOL,
}
WIRE_TYPES = REQUIRED | OPTIONAL


class _ReadSpan:
    def __init__(self, read_span, size):
        self.read_span = read_span
        self.size = size
        self.offset = 0

    def read(self, count):
        check(0<=count<=self.size-self.offset,'GGUF header exceeds mmap extent')
        if not count:
            return b''
        try:
            view = memoryview(self.read_span(self.offset,count)).cast('B')
        except (TypeError,ValueError) as error:
            raise ValueError('expected a contiguous GGUF mmap slice') from error
        check(view.readonly and view.nbytes==count,'expected a complete read-only GGUF mmap slice')
        self.offset += count
        return bytes(view)


def _roles_and_index(repo):
    root = Path(repo).resolve(strict=True)
    from .gguf import roles, index
    here = (root / 'compiler').resolve(strict=True)
    check(here == Path(__file__).resolve().parent and here.is_relative_to(root),
          'GGUF Compiler repository mismatch')
    pins = {index: '4b6c9d1290c6fe9d7744e269b8dd179fa6dd8d7264d3c8e95b5da8658b017502',
            roles: 'd51a816d92fd612833b86dbc0f8c5e541dcb8853bbd6f47fc78d2ac175cdba16'}
    for module, digest in pins.items():
        path = Path(module.__file__).resolve(strict=True)
        check(path.parent == here / 'gguf' and
              sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == digest,
              'GGUF parser identity differs')
    return roles,index


def _observe_wire(index, reader, size, *, upstream=False):
    r = index.Reader(reader)
    check(r.take(4)==b'GGUF','GGUF magic')
    version = r.val('I')
    check(version in (2,3),'only little-endian GGUF v2 and v3')
    nt,nk = r.val('Q'),r.val('Q')
    check(index.integer(nt,1,250000) and index.integer(nk,0,65536),'GGUF directory or metadata count')
    meta = {}
    for _ in range(nk):
        key = r.string(65535,True)
        tag = r.val('I')
        check(key not in meta,'duplicate GGUF metadata key')
        check(not key.startswith('split.') and key!='llama.rope.scaling.type','split or explicit RoPE scaling type')
        check(key not in WIRE_TYPES or tag==WIRE_TYPES[key],f'wrong GGUF wire type for {key}')
        meta[key] = r.value(tag)
    # f68 llama-model.cpp defaults to Hkv=H, n_rot=Dk and base=10000.0f.
    # roles.describe applies them before checking all matrix dimensions.
    # Stack still requires explicit fields. A present field keeps its type.
    optional = {'llama.attention.head_count_kv', 'llama.rope.dimension_count', 'llama.rope.freq_base'}
    required = REQUIRED.keys() - optional if upstream else REQUIRED.keys()
    check(required<=meta.keys(),'missing required GGUF wire metadata')
    check(meta['tokenizer.ggml.tokens']['type']==STRING,'tokenizer tokens must be a string array')
    a = meta.get('general.alignment',32)
    check(index.integer(a,1,1<<20) and a&(a-1)==0,'GGUF data alignment')
    entries,names,end = [],set(),0
    for _ in range(nt):
        name = r.string(63,True)
        rank = r.val('I')
        check(name not in names and index.integer(rank,1,4),'duplicate tensor name or invalid rank')
        names.add(name)
        dims = tuple(r.val('Q') for _ in range(rank))
        kind = r.val('I')
        check(kind in index.TYPES,'unsupported GGUF tensor type')
        dtype = index.TYPES[kind][0]
        offset = r.val('Q')
        check(offset==end,'GGUF tensor offset differs from cumulative padding in original directory order')
        count = index.extent(dtype,dims)
        entries.append((name,dims,dtype,offset,count))
        end += (count+a-1)//a*a
        check(end<=size,'GGUF tensor data exceeds mmap extent')
    r.take((-r.i)%a)
    check(r.i+end==size,'GGUF padded data extent differs from mmap size')
    return version,a,meta,r.i,r.sha.hexdigest(),entries


def dense_header(read_span, size, repo, *, upstream=False):
    """Verify wire and plain Q4_0 roles independently of Stack's geometry."""
    check(callable(read_span) and type(size) is int and 24<=size<(1<<63),'GGUF mmap callback or size')
    roles,index = _roles_and_index(repo)
    check(type(upstream) is bool,'GGUF frontend')
    version,a,meta,base,header_sha,entries = _observe_wire(index,_ReadSpan(read_span,size),size,
                                                        upstream=upstream)
    header = index.parse(_ReadSpan(read_span,size),declared_size=size,available=size)
    check((header.alignment,header.data,header.header_sha256,header.total)==(a,base,header_sha,size) and
          header.fields==meta,'GGUF header changed between wire check and index parse')
    indexed = tuple((t.name,t.dims,t.dtype,t.offset-base,t.size) for t in header.tensors)
    check(indexed==tuple(entries),'GGUF index no longer matches original wire directory')
    desc = roles.describe(header,version,private=True)
    check(desc.get('blocked')==[],'GGUF is outside the plain MAIN63 role contract')
    return desc,header.fields


def header_guard(read_span, size, repo):
    """Return the verified description restricted to the original Stack ABI."""
    desc,fields = dense_header(read_span,size,repo)
    # The current host adapter has stricter count/vocab limits than the
    # historical roles auditor. Reject before the native loader's asserts.
    check(1<=desc['layers']<=64 and 0<desc['vocab']<1<<20 and desc['hidden']==2048 and
          desc['ffn'] in (5632,6144) and (desc['d_k'],desc['heads'],desc['kv_heads']) in ((128,16,2),(64,32,4)),
          'GGUF geometry outside MAIN63 host scope')
    return desc,fields
