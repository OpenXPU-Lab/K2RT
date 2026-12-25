# SPDX-License-Identifier: Apache-2.0
"""One existing Stack owner, all returned rows. No runtime creation or prices."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import ROOT,canonical,need,sha,projection_shapes,_source_fields,_storage

CAP=512
ROW=8192


def waves(prefix,width):
    """An explicit independent geometry for controlled comparisons."""
    need(type(prefix) is int and type(width) is int and width in (128,129) and
         prefix in (width,CAP,768,1024),'wide geometry')
    return tuple((pos,min(width,prefix-pos)) for pos in range(0,prefix,width))


def layout(layers,ff,width,capacity=CAP):
    waves(width,width)
    need(capacity in (CAP,768,1024),'wide KV extent')
    sizes=_storage(layers,ff,width,capacity)
    # Preserve the order of the original wide packet, including the packed field.
    return {k:sizes[k] for k in ('private','scratch','packed','reserved','arena')}


def geometry(src,prefix):
    """Ordered logical demand. A request is not a measurement of a shared pool."""
    d,h,hk=src['d'],src['h'],src['hk']
    need(all(type(x) is int for x in (d,h,hk)) and
         (d,h,hk) in ((128,16,2),(64,32,4)),'GQA')
    layers=src['layers']
    schedule=waves(prefix,src['m'])
    footprint=layout(layers,src['ff'],src['m'],max(CAP,prefix))
    parts=[]
    for pos,m in schedule:
        keys=((pos+m+255)//256)*256
        tiles=tuple(min(128,m-i) for i in range(0,m,128))
        slices=layers*len(tiles)
        blocks=slices*((keys+511)//512)
        parts.append(dict(position=pos,m=m,selection=0,keys=keys,query_tiles=tiles,
            flash_calls=layers,slices=slices,key_blocks=blocks,
            row_kernels_expected=4*slices+3*blocks,submissions=7*layers,
            k_writes=layers,v_writes=layers,kv_bytes=layers*m*1024,
            revision=1+(layers+2)*(len(parts)+1),final_norm_rows=m,head_rows=m,
            flash_request=max(tiles)*h*(4*min(keys,512)+8*d+32)))
    return dict(footprint=footprint,waves=parts,weight_uploads=7*layers,
        commits=len(parts),activation_bytes_each_way=prefix*ROW,heads=len(parts),
        max_request=max(x['flash_request'] for x in parts),price=None)


def _verified(src,tokens,footprint):
    need(src['input'][2]==4*tokens and src['ids']==1 and src['layer']==0 and
         type(src['vocab']) is int and 2<=src['vocab']<=131072,'source')
    for k,x in footprint.items():
        need(type(src[k]) is int and src[k]==x,k)
    projection_shapes(src)


def corpus_declaration(src,blocks):
    need(type(blocks) is int and 1<=blocks<=12 and type(src['m']) is int and src['m']==128,
         'independent 512-row blocks')
    _verified(src,CAP*blocks,layout(src['layers'],src['ff'],src['m']))
    return dict(kind='corpus',edition='short',capacity=CAP,prefix=CAP,selection=0,dirty=0,
                blocks=blocks,source=src)


def declaration(src,prefix,edition):
    need(edition in ('long','short'),'build')
    g=geometry(src,prefix)
    need(prefix<=CAP or edition=='long','long edition required')
    _verified(src,prefix,g['footprint'])
    return dict(kind='wide76',edition=edition,capacity=max(CAP,prefix),prefix=prefix,
                selection=0,dirty=0,source=src)


def from_program(program,sm,si,prefix,*,blocks=None):
    kv=program.kv
    waves(prefix,kv.max_append)
    src=_source_fields(program,sm,si,kv.max_append,max(CAP,prefix))
    src.update(layout(src['layers'],src['ff'],kv.max_append,kv.capacity))
    if blocks is not None:
        need(kv.edition=='short' and prefix==CAP,'corpus edition')
        return corpus_declaration(src,blocks)
    return declaration(src,prefix,kv.edition)


def full_declaration(src):
    return dict(kind='full75',capacity=512,prefix=512,selection=0,dirty=0,source=src)


def bind(model,ids,plan,mh,ih,edition):
    from frontend import prepare
    width,prefix=plan['source']['m'],plan['prefix']
    waves(prefix,width)
    need(edition in ('short','long'),'edition')
    spec=prepare(model,ids,route='stack-'+edition,model_sha256=mh,input_sha256=ih,
                 prefix=prefix,width=width,capacity=max(CAP,prefix))
    need(canonical(plan)==spec.wire,'roles or schedule')
    return sha(spec.wire.encode())
