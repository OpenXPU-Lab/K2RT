# SPDX-License-Identifier: Apache-2.0
"""Model current W13 radix4 pipeline without calling any runtime."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import re

here=Path(__file__).resolve().parent
src=here
source=(src/'affine.xpu').read_text()
# The liveness model is bound to the reviewed rotation, indices and movement.
for text in (
    'tiles_per_cluster=columns/128', 'buf = item & 1, slot = item % 3',
    'acc_start + tile * 2', 'const int tile = cluster + item * 4',
    'const int delay = core == 3 ? 1 : core == 4 ? 1',
    'core == 2 ? 2 : core == 5 ? 3 : core == 6 ? 4 : core == 7 ? 5 : 0',
    'for (int step = 0; step < tiles_per_cluster + 5; ++step)',
    'weight + (tile * 2 * groups + base) * 512',
    'const int at = bank * window + b * 8',
    'int count = plane < 2 ? window : 2',
    'offsets[plane] + slot * count * 2',
    'rs_row_cfg_stride(1, 2)', 'tile * 32;', 'vectors(buf * 128), 128)',
    'ew_dsmadd(p, acc, acc, EW_L2E)', 'ew_cfg_coeff_scalar(4.f, 1.f, 0.f)',
    'constexpr int stage_offset[4] = {0, 2048, 4096, 4352}',
    'constexpr int stage_bytes = 4608',
    'constexpr int offsets[4] = {256, 448, 640, 664}',
):
    assert text in source,text
assert source.count('dma_o(')==1
assert len(re.findall(r'\bxfence_unlock\(engine\);',source))==2

def overlaps(a,b):
    a0,a1=a
    b0,b1=b
    return a0<b1 and b0<a1

def distinct(intervals):
    for i,a in enumerate(intervals):
        assert all(not overlaps(a,b) for b in intervals[:i])

# L1E offsets are in sixteen FP32 lanes per vector.
scatter=dict(mac0=(0,64),mac1=(128,192),scale=(256,352),min_code=(448,544),
             d=(640,652),dmin=(664,676),sums=(736,768),digit_tmp=(800,864),min_tmp=(864,896),
             factor=(928,932),digit_reduced=(960,1022),acc=(1024,1216),min_reduced=(1216,1244))
distinct(list(scatter.values()))
meta=[(256,32),(448,32),(640,4),(664,4)]

def model(k,n):
    G=k//32
    B=k//256
    T=n//128
    out=[]
    n_checks=0
    gm={r:[] for r in ('W','meta','Y','q','sums','gain')}
    for cluster in range(4):
        previous_acc=set()
        for wi,base in enumerate(range(0,G,16)):
            last=base+16==G
            # Prestage activation and sums before the synchronized tile loop.
            gm['q'] += [(4*k,1024),(base*64,1024),(2*k+base*64,1024)]
            gm['sums'].append((base*128,2048))
            if wi==0:
                gm['gain'].append((0,64))
            tokens={}
            for tick in range(T+5):
                entries=[]
                def IO(space,span,write,key):
                    entries.append((space,span,write,key))
                def emit(phase,delay):
                    i=tick-delay
                    if i<0 or i>=T:
                        return
                    tile=cluster+i*4
                    b,s=i%2,i%3
                    def reg(space,offset,count,write,key):
                        IO(space,(offset,offset+count),write,(key,i))
                    def l1meta(write):
                        for plane,(start,stride) in enumerate(meta):
                            reg('L1E',start+s*stride,stride,write,'meta'+str(plane))
                    if phase=='weight_dma':
                        reg('L2_0',b*16384,16384,True,'W')
                        gm['W'] += [((2*tile*G+base+h*G)*512,8192) for h in range(2)]
                    elif phase=='meta_dma':
                        reg('L2_1',b*4608,4608,True,'meta')
                        for idx,(planes,first,count) in enumerate(
                            [(G,base,16),(G,base,16),(B,base//8,2),(B,base//8,2)]):
                            prefix=(0,G,2*G,2*G+B)[idx]*n
                            gm['meta'].append(((prefix+(tile*planes+first)*32)*2,count*64))
                    elif phase=='weight_ds':
                        reg('L2_0',b*16384,16384,False,'W')
                        reg('L1W',b*2048,2048,True,'W')
                    elif phase=='meta_ds':
                        reg('L2_1',b*4608,4608,False,'meta')
                        l1meta(True)
                    elif phase=='mac':
                        reg('L1W',b*2048,2048,False,'W')
                        reg('L1E',b*128,64,True,'P')
                    elif phase=='ew':
                        reg('L1E',b*128,64,False,'P')
                        l1meta(False)
                        assert (i in previous_acc)==(wi>0)
                        if last:
                            reg('L2E',b*128,2,True,'Y')
                    elif phase=='rs':
                        reg('L2E',b*128,2,False,'Y')
                        reg('L2R',b*128,2,True,'Y')
                    else:
                        reg('L2R',b*128,2,False,'Y')
                        gm['Y'].append((tile*128,128))
                        out.append(tile)
                for phase,delay in [('weight_dma',0),('meta_dma',0),('weight_ds',1),('meta_ds',1),('mac',2),('ew',3),('rs',4),('y',5)]:
                    if last or delay<4:
                        emit(phase,delay)
                for i,(space,span,write,key) in enumerate(entries):
                    for other,region,other_write,other_key in entries[:i]:
                        assert not (space==other and (write or other_write) and overlaps(span,region)),(
                            k,n,cluster,wi,tick,entries)
                    if not write:
                        assert tokens[(space,span)]==key,(k,n,cluster,wi,tick,entries)
                    n_checks+=1
                for space,span,write,key in entries:
                    if write:
                        tokens[space,span]=key
            previous_acc=set(range(T))
    assert sorted(out)==list(range(4*T))
    lengths=dict(W=k*n,meta=n*(G+B)*4,Y=n*4,q=4*k+1024,sums=G*128,gain=64)
    for role,spans in gm.items():
        assert all(offset%64==0 and size%64==0 and offset+size<=lengths[role] for offset,size in spans)
        if role in ('W','meta','Y'):
            s=sorted(spans)
            assert s[0][0]==0 and s[-1][0]+s[-1][1]==lengths[role]
            assert all(a+size==b for (a,size),(b,_) in zip(s,s[1:]))
    return dict(k=k,n=n,tiles_per_cluster=T,checks=n_checks,ticks_per_cluster_window=T+5,
                last_output_tick=T+4,views={r:dict(bytes=lengths[r],requests=len(gm[r]),traffic_bytes=sum(sz for _,sz in gm[r])) for r in gm})

# Verify sliding reductions and that only two N16 banks are RS-visible.
def Reduce(size,steps):
    a=[(i,) for i in range(size)]
    for shift,count in steps:
        a=[a[i]+a[i+shift] for i in range(count)]
    return a
dots=Reduce(64,[(2,62),(1,61),(4,57)])
mins=Reduce(32,[(4,28),(2,26),(1,25)])
for j in range(0,57,8):
    assert sorted(dots[j])==list(range(j,j+8))
for j in range(0,25,8):
    assert sorted(mins[j])==list(range(j,j+8))
for b in range(2):
    for lane in range(32):
        mac_high, mac_low = lane//16, 2+lane//16
        assert (mac_low*16+b*8)-(mac_high*16+b*8)==32
        assert (lane//16)*16+lane%16==lane

report=dict(source_sha256=sha256(source.encode()).hexdigest(),
            l1e_vector_spans=scatter,models=[model(2048,12288),model(4096,2048)],
            engines=['DMAIN_0','DMAIN_1','MAC','DS_0','DS_1','EW','RS','DMAOUT'],
            device_runs=0)
print(json.dumps(report,indent=2))
