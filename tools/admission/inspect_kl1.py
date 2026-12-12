"""Fail-closed, offline KL1 image identity, ABI and physical DMA envelope admission."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

# name, byte counts, full input identities of payload, zero-padded image, ELF and lowering
PINS={
 'fixed':[
 (500,512,'d1c276182a73dab8836caf8e874a06bfaa8f2fa46e33c875591158e4f19d803a','69c629975ab7fe2c8c3cab998b09a3979406a7f3287369e1e74e06cc2128851d','8b1104298b5e55f1efd0285f6e34cd67b081a2f9273bcf68a45b1d2baade1087','bd8f4c2a37043cf6e7cd9f608e1408510bf0d5e750bf3e8ae8f44dfff2392a58'),
 (340,384,'5e5c947e36ee181febecdc16031a83a9342e9910cd5d011d1aac1b5fecec129e','9d9156213550a99ac9593e134d9b701f655a76f064ae85928c8078bda7696b80','386383b3dd746e380d7b5c03750e7d7c9264f5ef7d3a0f48163588f9f159dfa2','0c09bec48519c5501b59f24eabb2a0f5ae71b616171fa13e5937dd5528a9c379')],
 'rows16':[
 (892,896,'d5f7355715daa7bcf6d67ccc449e9c76888331871b6b8a3b505a21cce1486981','318ba2b5b91268bff4b53a1c6ab5606aa3f32cd21c58d0d7bf0aca359e148d06','d6d62e4875f805ef2b585caf257d6501798aa5678a9aaea8b0166178b5c7fbd0','b11c3ffb40f785ff5f6e2e3fbe9b44a5e20d71534ac76eec10d6532d5626686a'),
 (772,832,'35d2b6768240ed940f5555fd97634432172eabfe395c6317441cabd20aa825e4','c78e1b19391daa563245631d270be0ff081e3235077aaad5441019ec21256b02','4901e16bc1e48740c538eb122cd790c7b10d6478293ca2e79928a4782d7edb44','7323ad51d22b4d4b92f80b91d4afcca1990dc1fbe42894f83f8773e788687f20')]}
RETIRED={
 '0f3fbf509725c8c0b3f162670875cfd5c143a7653489a0938cf061e7dcdfed71',
 '8e5ea19fb21abb13cb429a11b4f71f4654d2e796e6b06e01b8fc3cce26d37674',
 '6beccb93c5e7b0381b40e336b42d5d4ced2f1ed52db26643b4c27ee043ab138f',
 '85eb389d3e089374d5f581f994d95a12592a65ff7647f570ff43252a24e4c7c5',
 '65b3a7d094f003342517fea2f9c3b21c749fde990312244dd3d41164eca07e19'}
FIXED_GRAPH='ab029d081438a5a09816ba0ed38476f692483d81de1fd4b07437a3776b049a73'
ROWS_GRAPH='af4a5bbe9d37e804cc01495d39fe05c9fcd4c7258001f6c3d39dfe633b843e57'
FIXED_OPEN_ELF=['75c7b70da9051e16a7b04572a9510b97f6b42289adc03403f469e147c54531f9',
                'c3efbb523d5d37145bfcb377aae57076debd4024ceecc752071e87308181f43d']


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def layout(profile):
    require(profile in PINS,'unknown kernel')
    return dict(profile=profile,pd=1,pci_address=256,model=0,geometry=[4,16],pc=0,words=6,
                pointers=[[0,8],[8,8],[16,8]],guard_bytes=64,alignment=64,
                hash=0,on_device=True,order=['q1','q2','x','w1','tmp','w2','y'],
                slots=[512,384,192,4288,192,2176,256] if profile=='fixed' else [896,832,192,4288,1152,2176,1152],
                stages=[['x','w1','tmp'],['tmp','w2','y']],stream='explicit-shared')


def validate(plan):
    # Canonical JSON distinguishes Python True from 1 and 1.0.
    expected=layout(plan.get('profile'))
    require(json.dumps(plan,sort_keys=True)==json.dumps(expected,sort_keys=True),'PD, launch ABI or allocation policy')
    return expected


def ranges(profile,stage):
    many=profile=='rows16'
    count=16 if many else 1
    x=1024 if many and stage==2 else 64
    w=(4096 if stage==1 else 2048)//count
    y=64 if many or stage==1 else 128
    tasks=[]
    slots=layout(profile)['slots'][2*(stage-1)+2:2*(stage-1)+5]
    for lane in range(count):
        reads=[[0,0,x],[1,w*lane,w]]
        if stage==1:
            if many: reads.append([1,4096,64])
            else: reads[1][-1]+=64
        writes=[[2,lane*y,y]]
        for slot,off,size in reads+writes:
            require(off%64==size%64==0 and 0<=off<off+size<=slots[slot]-128,'DMA outside allocation')
        tasks.append(dict(cluster=lane//4,core=lane%4,reads=reads,writes=writes))
    require([r['writes'][0][1] for r in tasks]==list(range(0,slots[2]-128,y)),'write ownership')
    return tasks


def check_image(raw,physical,pin):
    n,extent,h,padded,_,_=pin
    require(len(raw)==n and sha(raw)==h,'payload identity')
    require(raw[:4]==bytes.fromhex('040000f0') and raw[-4:]==bytes.fromhex('010000fc'),'entry or ret')
    require(len(physical)==extent==(n+63)//64*64 and physical==raw+bytes(extent-n)
            and sha(physical)==padded,'physical extent or tail')


def inspect(profile,folder,graph=None,host=None):
    plan=validate(layout(profile))
    result={'state':'static-only','device_verified':False,'plan':plan,'images':[]}
    graph_bytes=graph.read_bytes() if graph else b''
    if graph:
        require(sha(graph_bytes)==(FIXED_GRAPH if profile=='fixed' else ROWS_GRAPH),'VMFB drift')
        result['graph_sha256']=sha(graph_bytes)
    if host:
        blob=host.read_bytes()
        require(graph and blob.startswith(b'\x7fELF') and graph_bytes in blob and sha(blob) not in RETIRED,'host ELF identity')
        result['host_sha256']=sha(blob)
    for i,pin in enumerate(PINS[profile],1):
        n,extent,h,padded,elf_digest,ir_digest=pin
        name='k2rt_'+('rows16_' if profile=='rows16' else '')+'q'+str(i)
        stem=folder/f'q{i}'
        raw=stem.with_suffix('.bin').read_bytes()
        check_image(raw,raw+bytes(extent-n),pin)
        if graph:
            require(graph_bytes.count(raw)==1,'VMFB payload')
        elf=stem.with_suffix('.elf').read_bytes()
        ir=stem.with_suffix('.target.ll').read_bytes()
        if profile=='fixed' and sha(elf)==FIXED_OPEN_ELF[i-1]:
            elf_digest=FIXED_OPEN_ELF[i-1]
        require(sha(elf)==elf_digest and sha(ir)==ir_digest,'unreviewed ELF or target IR')
        require(elf[:7]==b'\x7fELF\x01\x01\x01' and struct.unpack_from('<HHII',elf,16)==(2,254,1,0),'ELF32 XPU entry')
        base=struct.unpack_from('<I',elf,32)[0]
        width,count,names=struct.unpack_from('<HHH',elf,46)
        require(width==40 and base+width*count==len(elf),'section table')
        sections=[struct.unpack_from('<10I',elf,base+j*width) for j in range(count)]
        require(not any(s[1] in (4,9) for s in sections),'relocations')
        executable=[s for s in sections if s[2]&4]
        require(len(executable)==1,'one code segment')
        sec=executable[0]
        require(sec[1:6]==(1,6,0,4096,n) and elf[4096:4096+n]==raw,'exact KERNEL segment')
        require(elf[sections[names][4]+sec[0]:].startswith(b'KERNEL\0'),'segment name')
        require(stem.with_suffix('.entry').read_text().strip()==name and
                stem.with_suffix('.symbols').read_text().strip()=='00000000 T '+name,'entry symbol')
        asm=stem.with_suffix('.asm').read_text(encoding='ascii')
        pairs=re.findall(r'^ +([0-9a-f]+): ((?:[0-9a-f]{2} ){4})',asm,re.M)
        require([int(a,16) for a,_ in pairs]==list(range(0,n-4,4)) and
                bytes.fromhex(''.join(b for _,b in pairs))==raw[4:],'disassembly bytes')
        text=ir.decode('ascii')
        require('xpu_kernel void @'+name+'(i32 addrspace(1)* %0, i32 addrspace(1)* %1, i32 addrspace(1)* %2)' in text,'pointer ABI')
        dma=ranges(profile,i)
        reads=list(map(int,re.findall(r'call void @llvm.xpu.gm2lm\([^\n]+i32 0, i32 (\d+)\)',text)))
        writes=list(map(int,re.findall(r'call void asm sideeffect "s_lm2gm [^\n]+?\(i32 (\d+),',text)))
        require([x[2] for x in dma[0]['reads']]==reads and writes==[dma[0]['writes'][0][2]] and
                asm.count('mfence')==len(reads)+1,'DMA or fence mismatch')
        result['images'].append(dict(symbol=name,raw=n,raw_sha256=h,extent=extent,zero_tail=extent-n,
            padded_sha256=padded,elf_sha256=elf_digest,ir_sha256=ir_digest,dma=dma))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',choices=PINS)
    p.add_argument('images',type=Path)
    p.add_argument('--graph',type=Path)
    p.add_argument('--host',type=Path)
    args=p.parse_args()
    print(json.dumps(inspect(args.profile,args.images,args.graph,args.host),indent=2))
