# SPDX-License-Identifier: Apache-2.0
"""Derive one standalone resident variant from the unchanged K52 stage."""
from pathlib import Path
from hashlib import sha256
import sys

pins = {
    'moe45.cpp':'06aa1c0273f90a90b5a3a5298a4458afe7b4aac5b5f18fb0d0d7abc3a98a681e',
    'moe45.h':'a2914fdc3d425f59fb5e851a6be4ea8d9cd20c9821f0781130adecd5cb022479',
    'plan.inc':'108acb3b27b294ae886b71c88aee464412ebdc84d30b42ff726ad4e8f87a813d',
    'resident.cpp':'80138c3cf12ad7b4095059cba25f62f918c5cf7d67c2783ef30b19168df2cb86',
    'rows46.h':'5ce0d1a51b57eb40d6c949919bb1bbec8841b2d721526867bfcaa5ef842c8e1a',
}
extra = '''            {"mac32.bin","k2rt_moe53_mac_m32","944ac27b7fdb1e0393490fe1450f40867ae9947766103a62a810aaa880ba9a20",
                2304,1,5,{1,1,1,2,2}},
            {"fold32.bin","k2rt_iq3s_fold53_m32","a1b9f7c420a9460eda7311d63f905d1a0603272404d28eee12606bf0b61f4c4f",
                6848,16,6,{1,1,1,1,2,2}},
            {"append32.bin","k2rt_moe53_append","95ed96b8e3c86072aa0ef0e3ad02a3b0e90eefbe0928d19b2c299f2108f620f6",
                9088,16,12,{1,1,1,1,1,1,1,1,1,1,2,2}},
'''
width = '''            // Route validation above proves uniqueness per row. Do not
            // change ticket boundaries for a window with no M32 job.
            unsigned n=unsigned(std::min<size_t>(16,rows-first));
            if(rows-first>=32){
                unsigned char frequency[256]{};
                for(size_t j=0;j<32*8;++j){
                    const auto id=uint32_t(ids[first*8+j]);
                    check(id<256,"wide route");
                    if(++frequency[id]==32){n=32; break;}
                }
            }'''
changes = {
    'resident.cpp':[
        ('handles[16]','handles[19]'),('endpoints[16*20]','endpoints[32*20]'),
        ('extra[7],extra[8]};','extra[7],extra[8],extra[9],extra[10],extra[11]};'),
        ('r=0;r<16;++r) for(size_t i=0;i<slot_bytes','r=0;r<32;++r) for(size_t i=0;i<slot_bytes'),
        ('max_groups=32','max_groups=64'),('off==53452288','off==106704384'),
        ('        };\n        uint64_t h[9]{};',extra+'        };\n        uint64_t h[12]{};'),
        ('i==5 || i==7);','i==5 || i==7 || i==9);'),
        ('            const unsigned n=unsigned(std::min<size_t>(16,rows-first));',width),
        ('route[128]','route[256]'),('experts[256]','experts[512]'),
        ('group_counts[3]{}','group_counts[4]{}'),('work[32*8]','work[64*8]'),
        ('width=remaining>=16','width=remaining>=32 ? 32 : remaining>=16'),
        ('groups<32','groups<64'),('width==8 ? 1 : 2','width==8 ? 1 : width==16 ? 2 : 3'),
        ('group_counts,3,ticket','group_counts,4,ticket'),
        ('first=0;first<rows;first+=16','first=0,turn=0;first<rows;++turn'),
        ('i=(first/16)%2','i=turn%2'),('first+16<rows','first+n<rows'),
        ('&& n==std::min<size_t>(16,rows-first)','&& (n==32 ? rows-first>=32 && group_counts[3] : n==std::min<size_t>(16,rows-first))'),
        ('[&make,&next,first]','[&make,&next,first,n]'),
        ('make(next,first+16)','make(next,first+n)',2),
        ('-44*group_counts[2];','-44*group_counts[2]-92*group_counts[3];'),
        ('g16=%u ns=', 'g16=%u g32=%u ns='),
        ('group_counts[2],U(r.abi_elapsed_ns)','group_counts[2],group_counts[3],U(r.abi_elapsed_ns)'),
        ('trace52(layer,pd,current,next,window);\n            }','trace52(layer,pd,current,next,window);\n            }\n            first+=n;'),
    ],
    'moe45.cpp':[
        ('max_rows = 16, max_jobs = 32','max_rows = 32, max_jobs = 64'),
        ('array<size_t,16> positions','array<size_t,32> positions',2),
        ('lanes = found >= 16','lanes = found >= 32 ? 32 : found >= 16'),
        ('h[i?11:7]','h[i?(job.lanes==32?18:11):7]'),
        ('mac = job.lanes == 16','mac = job.lanes == 32 ? 16 : job.lanes == 16'),
        ('fold = job.lanes == 16','fold = job.lanes == 32 ? 17 : job.lanes == 16'),
        ('t.rows>16 || t.groups>32','t.rows>32 || t.groups>64'),
        ('k2rt_moe45_run','k2rt_moe53_run'),
    ],
    'moe45.h':[
        ('K2RT_MOE45_ABI = 2','K2RT_MOE45_ABI = 3'),('HANDLE_COUNT = 16','HANDLE_COUNT = 19'),
        ('handles[16]','handles[19]'),('Fold16. Pointer signature unchanged,','Fold16,MAC32,Fold32,append32.'),
        ('ABI 2 requires a 16-entry','ABI 3 requires a 19-entry'),('of 16/8/4','of 32/16/8/4'),
        ('1..16, capacity 0..32','1..32, capacity 0..64'),('k2rt_moe45_run','k2rt_moe53_run'),
        ('counts[3]','counts[4]'),('array<Span,272>','array<Span,544>'),
    ],
    'plan.inc':[('109051904ULL','218103808ULL',2)],
}

def build(src,out):
    files={}
    for name,digest in pins.items():
        raw=(src/name).read_bytes()
        if sha256(raw).hexdigest()!=digest: raise ValueError(name)
        text=raw.decode()
        for a,b,*n in changes.get(name,()):
            if text.count(a)!=(n or [1])[0]: raise ValueError((name,a,text.count(a)))
            text=text.replace(a,b)
        files[name]=text.encode()
    out.mkdir(exist_ok=False)
    for name,raw in files.items(): (out/name).write_bytes(raw)

if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
