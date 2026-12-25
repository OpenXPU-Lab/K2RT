# SPDX-License-Identifier: Apache-2.0
"""Synthetic GGUF directory only. Assert no access to tensor storage."""
from struct import pack


def fixture(d, f, *, width=2048, kv=256, version=3, default_base=False, spm=False, mha=False):
    def s(v):
        raw = v.encode('ascii')
        return pack('<Q', len(raw)) + raw
    meta = [('general.architecture',8,s('llama')),
            ('general.file_type',4,pack('<I',2)),
            ('tokenizer.ggml.tokens',9,pack('<IQ',8,3)+s('a')+s('b')+s('c')),
            ('llama.attention.layer_norm_rms_epsilon',6,pack('<f',1e-5)),
            ('llama.rope.freq_base',6,pack('<f',10000))]
    if default_base:
        meta.pop()
    if spm:
        meta.append(('tokenizer.ggml.model',8,s('llama')))
    for name, val in [('block_count',2), ('embedding_length',width), ('context_length',1024),
                      ('feed_forward_length',f), ('attention.head_count',width//d),
                      ('attention.head_count_kv',kv//d), ('rope.dimension_count',d)]:
        if not mha or name not in ('attention.head_count_kv','rope.dimension_count'):
            meta.append(('llama.'+name,4,pack('<I',val)))
    names = ('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down')
    dims = ((width,width),(width,kv),(width,kv),(width,width),(width,f),(width,f),(f,width))
    roles = []
    for l in range(2):
        roles += [(f'blk.{l}.{n}.weight', ds, 2) for n,ds in zip(names,dims)]
        roles += [(f'blk.{l}.{n}_norm.weight', (width,), 0) for n in ('attn','ffn')]
    roles += [('output_norm.weight',(width,),0),('token_embd.weight',(width,3),2),('output.weight',(width,3),14)]
    head = bytearray(pack('<4sIQQ',b'GGUF',version,len(roles),len(meta)))
    for n,t,data in meta:
        head.extend(s(n)+pack('<I',t)+data)
    # Intentionally permute the file directory, independently of the program.
    placed = {}
    pos = 0
    for name,shape,kind in roles[1::2]+roles[::2]:
        head.extend(s(name)+pack('<I',len(shape))+pack('<'+'Q'*len(shape), *shape)+pack('<IQ',kind,pos))
        k,n = shape if len(shape)==2 else (width,1)
        length = {0:k*n*4,2:k*n//32*18,14:k*n//256*210}[kind]
        placed[name] = (pos,length,k,n,kind)
        pos += (length+31)//32*32
    head.extend(bytes(-len(head)%32))
    rows = []
    for name,_,_ in roles:
        off,length,k,n,kind = placed[name]
        rows.append([name,off+len(head),length,k,n,kind])
    return bytes(head),len(head)+pos,rows
