# SPDX-License-Identifier: Apache-2.0
"""Compiler smoke test with no model or tensor payload."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT),str(HERE)]
from metadata import fixture
from compiler.kl1_header63 import header_guard
from compiler.kl1_model63 import program_from_roles


def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('invalid mapping was accepted')


def main():
    cases=0
    for d,ff in ((128,6144),(64,5632)):
        raw,n,physical=fixture(d,ff)
        def read(a,b):
            assert 0<=a<=a+b<=len(raw)
            return raw[a:a+b]
        desc,fields=header_guard(read,n,ROOT)
        assert desc['header_bytes']==len(raw)
        for edition in ('short','long'):
            for rows in (1,64,128,129):
                p=program_from_roles(desc,'1'*64,header_fields=fields,edition=edition,capacity=512,max_append=rows)
                roles=[x for l in p.layers for x in (*l.matrices,*l.norms)]
                roles.extend([p.final_gamma,p.embedding,p.head])
                assert [(x.name,x.offset,x.size) for x in roles]==[tuple(x[:3]) for x in physical]
                cases+=1
        with TemporaryDirectory() as root:
            (Path(root)/'compiler').mkdir()
            rejected(lambda:header_guard(read,n,Path(root)))
        for bad in (b'NONE'+raw[4:],raw[:4]+bytes(4)+raw[8:],
                    raw.replace(b'blk.0.attn_k.',b'blk.0.attn_q.'),
                    raw.replace(b'blk.0.attn_q.',b'blk.0.attn_x.')):
            rejected(lambda:header_guard(lambda a,b:bad[a:a+b],n,ROOT))
    print('PASS',cases,'metadata plans and 10 refusals')


if __name__=='__main__':main()
