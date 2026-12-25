# SPDX-License-Identifier: Apache-2.0
"""Private offline build receipt verification. Does not load code or contact XRE."""
from pathlib import Path
import sys,re,struct,hashlib,json
def need(test,name):
    if not test:raise ValueError(name)
def sha(b):return hashlib.sha256(b).hexdigest()
def kernel(elf):
    need(elf[:6] in (b'\x7fELF\x01\x01',b'\x7fELF\x02\x01'),'elf')
    wide=elf[4]==2
    off=struct.unpack_from('<Q' if wide else '<I',elf,40 if wide else 32)[0]
    step,count,strings=struct.unpack_from('<HHH',elf,58 if wide else 46)
    def section(i):
        x=off+step*i
        name,kind=struct.unpack_from('<II',elf,x)
        start,size=struct.unpack_from('<QQ' if wide else '<II',elf,x+(24 if wide else 16))
        return name,kind,elf[start:start+size]
    labels=section(strings)[2]
    sections=[section(i) for i in range(count)]
    code,=[b for name,kind,b in sections if labels[name:].split(b'\0')[0]==b'KERNEL']
    need(not any(kind in (4,9) and content for _,kind,content in sections),'relocations')
    return code
def audit(lib,component):
    def pair(name,digest,cl=True):
        left,right=[(lib/(('cl-' if cl else '')+k)/name).read_bytes() for k in ('a','b')]
        need(left==right and sha(left)==digest,name)
        return left
    name='kunlun-kv-max-visible57.'
    code=pair(name+'bin','c92645e03d0c0c6d024153b24edb3d99b094a56c3908ab8f028fa4cddccaddb8')
    entry=pair(name+'entry','b78156d9033843780ef797c3e6e0e28fd3171dbe292b3be7c35528582627d610')
    elf=pair(name+'linked.elf','e9acbad35ce4cdd8fac564e49284cf164ebef3ef5931fcae8a4f9ca917398e6f')
    asm=pair(name+'device.s','52fde080a6edf4009cf079bd31b8d72fa2969b9c1e2d86a1e8dd6ed3732f7e77').decode()
    need(kernel(elf)==code and entry.strip()+b':' in asm.encode(),'image extraction')
    need(len(code)==1944 and (len(code)+255)//256*256+256==2304,'extent')
    need(re.findall(r'addi sp, (?:sp|zero), (-?\d+)',asm)==['16256','-384','384'],'frame')
    need(not re.search(r'\b(?:call|jal|jalr)\b',asm),'out of line call')
    need(asm.count('l_gm2lm')==4 and asm.count('s_lm2gm')==2 and
         asm.count('cfg_haddr')==asm.count('mfence')==6,'dma sites')
    parts=re.findall(r'\b(?:cfg_haddr|l_gm2lm|s_lm2gm|mfence)\b',asm)
    need(parts==sum((['cfg_haddr',op,'mfence'] for op in ['l_gm2lm']*4+['s_lm2gm']*2),[]),'dma order')
    dso=pair('libkunlunk200.so','c640789395b0a3066b0fe27ae55ad21b24a132c71c345d5d3e02ef17440eca25',False)
    need(b'K2RT_KL1_KV57' in dso,'provider')
    left,right=[(component/k/'kvcheck57').read_bytes() for k in ('a','b')]
    need(left==right and sha(left)=='4026d1ce9ae33993070482ee1faf4d171b4aca5bf2e4620b573d8959c23dbe26'
         and left.count(code)==1,'component')
    plan=(component/'plan.jsonl').read_bytes()
    need(sha(plan)=='1e7d27d0df3d880040470af7d7c8c81582d945c9bfed42628d635ce2f2a64d4e','plans')
    cases=list(map(json.loads,plan.splitlines()))
    for i,c in enumerate(cases):
        need(c['index']==i and c['s']%32==0 and 1<=c['m']<=128 and 1<=c['s']<=16384,'case')
        need(c['x']+c['y']<=c['arena_bytes']<32*2**20,'arena')
    return dict(cases=len(cases),image_bytes=len(code),loader_bytes=2304,frame=384,
                workers=64,reduce_workers=2,partial_bytes=512,component=sha(left),provider=sha(dso))
if __name__=='__main__':print(json.dumps(audit(*map(Path,sys.argv[1:]))))
