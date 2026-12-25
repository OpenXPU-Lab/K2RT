# SPDX-License-Identifier: Apache-2.0
"""Terminal-row contrasts from completed short graph archives. No execution or pricing."""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from model_evidence import canonical, decode, need, projection_shapes, read, sha, stamp
from model_teacher import totals, validate, verify_rows


def _pin(value):
    need(type(value) is str and re.fullmatch('[0-9a-f]{64}',value), 'owner digest')
    return value


@dataclass(frozen=True)
class Terminal:
    model: str
    request: str
    program: str
    receipt: str
    history: str
    mask: int
    position: int
    vocab: int
    rows: int
    offset: int
    file_bytes: int
    hidden: bytes
    score: bytes


def terminal(out, hidden, scores, *, program, report_sha256, hidden_sha256, scores_sha256):
    """Inputs are paths and hashes authenticated by the owner, never obtained from the files."""
    need(sys.byteorder=='little', 'endian')
    report = decode(read(Path(out),_pin(report_sha256)))
    p = report['plan']
    need(set(p)=={'prefix','selection','dirty','source'} and p['selection'] in (0,1)
         and p['dirty']==0, 'clean paired short audit only')
    src = p['source']
    expected = dict(v=73,model=_pin(report['model']),input=_pin(report['input']),plan=p,
                    closed=True,**totals(p))
    validate(expected, report)
    need(not any(report['paths']), 'unexpected path')
    projection_shapes(src)
    name, offset, length, k, v, kind = src['roles'][-1]
    need((name,length,k,v,kind)==('output.weight',1680*v,2048,src['vocab'],14) and
         type(offset) is int and offset%4==0 and 24<=offset<=src['model'][2]-length,
         'Q6_K region')
    n = (p['prefix']-1)%64+1
    need(n>=2,'no width contrast')
    mask = p['selection']

    def take(path, pin, width, begin, count):
        path = Path(path)
        need(not path.is_symlink() and path.is_file(),'stream')
        with path.open('rb') as f:
            original = stamp(f)
            verify_rows(f,width,report,_pin(pin))
            f.seek(begin*width*4)
            data = f.read(count*width*4)
            need(len(data)==count*width*4 and stamp(f)==original, 'stream changed')
            return data

    h = take(hidden,hidden_sha256,2048,0 if mask else p['prefix']-n,1 if mask else n)
    z = take(scores,scores_sha256,v,0 if mask else p['prefix']-1,1)
    # The controller pins both files. Their local filesystem stamps differ on replay.
    geometry = dict(src,model=src['model'][2],input=src['input'][2])
    return Terminal(report['model'],report['input'],_pin(program),report_sha256,
                    sha(canonical(geometry).encode()),mask,p['prefix']-1,v,n,offset,
                    src['model'][2],h,z)


def _pair(a,b):
    need((a.mask,b.mask)==(0,1) and a.receipt!=b.receipt, 'order')
    for field in ('model','request','program','history','position','vocab','rows','offset','file_bytes'):
        need(getattr(a,field)==getattr(b,field), field)
    need(2<=a.rows<=64 and 2<=a.vocab<=131072 and a.offset%4==0 and
         24<=a.offset<=a.file_bytes-1680*a.vocab and a.file_bytes<=8<<30, 'bounds')
    need(len(a.hidden)==8192*a.rows and len(b.hidden)==8192 and
         len(a.score)==len(b.score)==4*a.vocab, 'terminal bytes')


def command(a,b,model_fd,*,model_sha256):
    """The parent pins the entire read-only file and passes this open descriptor to the child."""
    _pair(a,b)
    need(_pin(model_sha256)==a.model, 'model identity')
    st = stamp(model_fd)
    need(model_fd.fileno()>2 and st[2]==a.file_bytes and not model_fd.writable(),'model handle')
    return ('k2rt-head-cross',str(model_fd.fileno()),str(a.offset),str(a.vocab),
            str(a.rows),canonical(st)), a.hidden+b.hidden


def review(a,b,raw,*,runner_sha256,raw_sha256):
    """The caller checks the child exit, binary, loaded libraries and descriptor stability."""
    _pair(a,b)
    size = 4*a.vocab
    need(type(raw) is bytes and len(raw)==4*size and sha(raw)==_pin(raw_sha256),'CPU rows')
    cells = [raw[i*size:(i+1)*size] for i in range(4)]
    need(cells[0]==a.score and cells[3]==b.score, 'archived diagonal mismatch')
    hidden = (a.hidden[-8192:],b.hidden)
    if hidden[0]==hidden[1]:
        need(cells[:2]==cells[2:], 'same hidden changed output')
    record = []
    for i,cell in enumerate(cells):
        values = memoryview(cell).cast('f')
        need(all(map(math.isfinite,values)), 'nonfinite CPU scores')
        record.append(dict(origin=('all','last')[i//2], width=1 if i%2 else a.rows,
                           hidden=sha(hidden[i//2]), scores=sha(cell)))

    def contrast(i,j):
        x,y = [memoryview(cells[k]) for k in (i,j)]
        w,u = x.cast('f'),y.cast('f')
        return dict(words_different=sum(a!=b for a,b in zip(x.cast('I'),y.cast('I'))),
                    max_abs=max(abs(a-b) for a,b in zip(w,u)),
                    same_winner=max(range(len(w)),key=w.__getitem__)==max(range(len(u)),key=u.__getitem__))

    return dict(model=a.model,input=a.request,program=a.program,runner=_pin(runner_sha256),
                reports=[a.receipt,b.receipt],archive=raw_sha256,position=a.position,
                vocab=a.vocab,cells=record,width_all=contrast(0,1),width_last=contrast(2,3),
                hidden_batch=contrast(0,2),hidden_single=contrast(1,3),observed=contrast(0,3),
                price=None)
