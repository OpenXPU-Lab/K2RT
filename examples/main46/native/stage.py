# SPDX-License-Identifier: Apache-2.0
"""Apply the rows ABI to the known MAIN45 sources in a new directory."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
def pinned(path, digest):
    data = path.read_bytes().replace(b'\r\n', b'\n')
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'unexpected source: {path.name}')
    return data.decode('utf8')

def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('MAIN45 staging anchor mismatch: '+old)
    return text.replace(old,new)

def stage(root, out):
    base = root/'examples/main45'
    moe = base/'operators/moe'
    native = base/'native'
    src = pinned(native/'resident.cpp','3b7a333f0fbaf29fbd2615132591b04720bbf2a9f7844e88395c82f61cde9fbc')
    plan = pinned(native/'plan.inc','0b4eba6339095958ce0aaff7c9b107a31206ddea5af67c82a7042132d9a9f28f')
    pinned(native/'dispatch.h','55b4337d14e5f017a06f330182773c4856b2339337017dc14341037138714f43')
    pinned(native/'dispatch.cpp','a135cbdaebeccd4bf0275aff2419bfa8aba6976f722fdbe62fd78dfbd9250a54')
    plan = once(plan,'{17,0,4194304ULL}', '{17,0,58720256ULL}')
    plan = once(plan,'{18,1,27262976ULL}', '{18,1,58720256ULL}')
    src = once(src,'#include "dispatch.h"', '''#include "dispatch.h"
#include "moe45.h"
#include "rows46.h"
#if !defined(K2RT_MOE44_GU) || K2RT_MOE44_GU != 1
#error MAIN46 requires the measured GU Fold43E path
#endif''')
    src = once(src,'    void bind_extra(unsigned pd){',
               (HERE/'rows46.inc').read_text(encoding='utf8')+'\n    void bind_extra(unsigned pd){')
    anchor = '        for(unsigned i=0;i<std::size(plan::constants);i++){'
    src = once(src,anchor,'        bind46(pd,off);\n'+anchor)
    src += '''
extern "C" int k2rt46_top8_rows_v1(void *ptr,uint32_t layer,uint32_t rows,const int32_t *ids,
                                   const float *coeff,const float *x,float *y) try {
    auto p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.run_rows(layer,rows,ids,coeff,x,y);}):-1;
} catch(...){return -1;}
'''
    files = {'resident.cpp':src, 'plan.inc':plan, 'rows46.h':(HERE/'rows46.h').read_text(encoding='utf8'),
             'moe45.cpp':pinned(moe/'moe45.cpp','92d0796ef0bd86e213734771030bf85a261ff8bac4db888630d192c46adf48e4'),
             'moe45.h':pinned(moe/'moe45.h','e61b7802114daa08d2de003b7c7414b982ffe099292748bc64b79e07eecbb445')}
    out.mkdir()
    for name,text in files.items():
        (out/name).write_bytes(text.encode('utf8'))

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('usage: stage.py K2RT_ROOT NEW_STAGE')
    stage(Path(sys.argv[1]),Path(sys.argv[2]))
