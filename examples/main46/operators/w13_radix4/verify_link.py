# SPDX-License-Identifier: Apache-2.0
"""Check linked programs with the checkout's KL1 admission. No DSO or device."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_asm import check
from check_schedule import model

if not __debug__:
    raise RuntimeError('assertions required')
src = Path(__file__).resolve().parent
checkout,build = map(Path,sys.argv[1:])
sys.path.insert(0,str(checkout/'tensor/kl1_isa8'))
from admission import admit_files
def sha(blob):
    return sha256(blob).hexdigest()

reference=checkout/'examples/main46/operators/w13ew'
for dep in ('activation-stage.h','w13_mac.h','sd-helpers.h'):
    assert (src/dep).read_bytes()==(reference/dep).read_bytes()
assert sha((src/'affine.xpu').read_bytes())=='5e0435bef83173cb9f4412c0e98bac47264cd876e9864092713f253b9a27039b'
raw=(src/'images.json').read_bytes()
assert sha(raw)=='a9f7b6ae01d0ec9d76d0ec3eca83726abd4d6a568b5de00f7be3d2485e28a1f9'
pins=json.loads(raw)
images={}
for stem,k,n in [('qkvz',2048,12288),('out',4096,2048)]:
    name='k2rt46b_w13r4_'+stem+'_m1'
    a=build/'a'/stem
    b=build/'b'/stem
    for ext in ('bin','elf','ll'):
        data=a.with_suffix('.'+ext).read_bytes()
        assert data==b.with_suffix('.'+ext).read_bytes()
    ir=a.with_suffix('.ll').read_text()
    asm=a.with_suffix('.asm').read_text()
    B,G=k//256,k//32
    assert asm.replace('/out/a/','/out/b/')==b.with_suffix('.asm').read_text()
    assert asm.count(f'00000004 {name}:')==1 and '<unknown>' not in asm
    sig,=re.findall(rf'^define dso_local xpu_kernel void @{name}\((.*)\) local_unnamed_addr',ir,re.M)
    assert sig.count('addrspace(1)*')==6
    frames=list(map(int,re.findall(r'addi\s+sp, sp, -(\d+)\b',asm)))
    assert frames==[384,32]
    assert re.search(r'addi\s+sp, zero, 16256',asm)
    assert 'call void @llvm.xpu.l2_mov_2d_cfg(i32 1024, i32 '+str(2*k)+', i32 2, i32 0)' in ir
    cp=[line.strip() for line in ir.splitlines() if 'call void @llvm.xpu.l2_mov(' in line]
    sizes=[re.search(r', i32 (\d+|%\d+), i32 (\d+)\)',line).groups() for line in cp]
    assert [v for v,_ in sizes[:4]]==['2048','1024','1024','8192']
    assert len(sizes)==6 and sizes[2][1]=='4' and sizes[4][0].startswith('%') and sizes[5]==('128','0')
    assert len(re.findall(r'\bl2_mov\b',asm))>=len(sizes)
    assert ir.count('call void @llvm.xpu.gm2lm(')==1
    assert re.search(r'call void @llvm.xpu.gm2lm\([^\n]+, i32 0, i32 64\)',ir)
    assert 'call void @llvm.xpu.rs_cfg(i32 0, i32 1, i32 2, i32 1)' in ir
    assert len(re.findall(r'\brs_row\b',asm))==2
    assert len(re.findall(r'call void @llvm.xpu.mm\([^\n]+, i32 18\)',ir))==2
    assert len(re.findall(r'call void @llvm.xpu.mm_acc\([^\n]+, i32 18\)',ir))==2
    proof=admit_files(a.with_suffix('.elf'),a.with_suffix('.asm'),image=a.with_suffix('.bin'),engine='sdnn')
    raw=a.with_suffix('.bin').read_bytes()
    pad=(len(raw)+63)&~63
    images[stem]=dict(admission=asdict(proof),entry=name,elf_pc=4,loader_pc=0,
                       loader_bytes=pad,loader_sha256=sha(raw.ljust(pad,bytes(1))),native_grid=[4,8],
                       signature=sig,static_l2=cp,entry_frame=frames[0],deepest_frame=sum(frames),
                       weights=n*k,metadata=n*(G+B)*4,activation=4*k+1024,
                       sums=G*128,gain=64,output=n*4)

    pin=pins[stem]
    assert pin['entry']==name and len(raw)==pin['image_bytes'] and sha(raw)==pin['image_sha256']
    assert pad==pin['loader_bytes']==6400 and sha(raw.ljust(pad,bytes(1)))==pin['loader_sha256']
    assert sha(a.with_suffix('.elf').read_bytes())==pin['elf_sha256']
    assert len(raw)//4==pin['decoded_words']
    assert proof==admit_files(b.with_suffix('.elf'), b.with_suffix('.asm'), image=b.with_suffix('.bin'), engine='sdnn')
    images[stem]['sites']=check(a.with_suffix('.asm'),stem)
    images[stem]['schedule']=model(k,n)
    assert images[stem]['sites']==check(b.with_suffix('.asm'),stem)
print(json.dumps(images,sort_keys=True,indent=2))
