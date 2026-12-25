# SPDX-License-Identifier: Apache-2.0
"""Native96 callback programs, using the K2RT MAIN57 Top8 emitter and MAIN58 ABI.
No runtime, implicit registration, physical allocation or launch authority.
"""
from dataclasses import dataclass
from hashlib import sha256
from struct import iter_unpack, pack
from . import kl1_top8 as top
from .kl1_iq import FORMATS, Region
from .kl1_iq_group import Group
from .portfolio import check, digest, pin
from .v04.commands import Launch, Wait, View

ROLES = ('enc','sdnn','wide','combine','decIQ2_S','foldIQ2_S','decIQ3_XXS','foldIQ3_XXS')
SHAPES = {'g':(2048,1024),'d':(512,2048)}
ROM = {'IQ2_S':8256, 'IQ3_XXS':1216}


@dataclass(frozen=True)
class Pool:
    pd: int
    generation: int
    reservation: int
    origin: int
    capacity: int
    address: int
    occupied: int
    pending: int
    reuse_combine: bool


@dataclass(frozen=True)
class Program:
    request: dict | None   # isolated review only
    pool: Pool
    regions: tuple
    arms: tuple
    references: tuple
    manifest: str


def sha(data):
    return sha256(data).hexdigest()


def _eligible(ids, coeff, x, count):
    rows = len(ids)//32
    check(all(type(v) is bytes for v in (ids,coeff,x)) and
          len(ids)==len(coeff)==32*rows and len(x)==8192*rows, 'input spans')
    seen = set()
    for i, (route, weights) in enumerate(zip(iter_unpack('<8i',ids),iter_unpack('<8f',coeff),strict=True)):
        row = x[i*8192:(i+1)*8192]
        if (len(set(route)) != 8 or min(route)<0 or max(route)>=count or row in seen or
                any(not 0 < v <= 1 for v in weights)):
            return False
        total = 0.
        for v in weights:
            total += v
        if abs(total-1) > 2**-19:
            return False
        seen.add(row)
    return all(not (v&0x7fffffff) or 0x2b800000<=v&0x7fffffff<=0x5f800000
               for v, in iter_unpack('<I',x))


@dataclass(frozen=True)
class Route:
    rows:int
    experts:tuple
    jobs:tuple

    def positions(self):
        return tuple(i for _,slots in self.jobs for i in slots)



def _route(ids):
    by={}
    for i,e in enumerate(ids):by.setdefault(e,[]).append(i)
    jobs=[]
    for e,v in sorted(by.items()):
        at=0
        while at<len(v):
            width=4 if at+4<=len(v) and v[at+3]//8==v[at]//8+3 else 1
            jobs.append((e,tuple(v[at:at+width])))
            at+=width
    r=Route(len(ids)//8,tuple(sorted(by)),tuple(jobs))
    return r

def layout(r,formats):
    m=r.rows
    sizes=dict(x=m*8192,coef=m*256,h=m*16384,y=m*8192)
    for (side,(k,n)),fmt in zip(SHAPES.items(),formats,strict=True):
        rows=m if side=='g' else 8*m
        for name,z in dict(raw=len(r.experts)*k*n//256*FORMATS[fmt][2],rom=ROM[fmt],q=rows*32*k,
                           da=rows*256,status=rows*256,w=k*n,p=8*m*k*n//4,y=8*m*n*4).items():
            sizes[side+name]=z
    return sizes



def schedule(r):
    # 1 GU activation, 8 Down activations, 2 combines, 16 folds per callback row.
    fixed=27*r.rows+2*len(r.experts)
    return [('A',fixed+16*r.rows),('B',fixed+2*len(r.jobs))]

def _emit(r,formats,desc,full,capacity):
    """Strict PD0. Direct reads of row activations. Fold writes to original row/rank views."""
    from compiler.v04.commands import View,BUFFER,U32,Signature,Kernel,Operation,Launch,Wait,lower
    sizes=layout(r,formats)
    caps={(0,full['x'].allocation):capacity}
    def sub(k,i=0,stride=None,n=None):
        stride=stride or sizes[k]
        n=n or stride
        check(0<=i*stride and i*stride+n<=sizes[k] and i*stride%256==0,'slot')
        return View(0,full[k].allocation,full[k].offset+i*stride,n)
    reg={};choice={}
    def op(role,views,scalars):
        sig=Signature('moe',tuple(str(s) for s in scalars),(role,))
        t=desc[role]
        def spans(s):
            check(s==scalars,'wrong scalar')
            return tuple(v.size for v in views)
        kernel=Kernel(sig,t['symbol'],(BUFFER,)*len(views)+(U32,)*len(scalars),4,t['cores'],
                      frozenset(['kl1.'+t['engine']]),spans,pointer_alignment=256)
        reg.setdefault(role,kernel)
        prev=choice.setdefault(sig,kernel)
        check(prev.pointer_spans(scalars)==spans(scalars),'conflicting ABI')
        return Operation(0,sig,views+scalars)
    def build(wide):
        result=[]
        for (a,(k,n)),fmt in zip(SHAPES.items(),formats,strict=True):
            gu=a=='g';stride=k*n//256*FORMATS[fmt][2]
            for i,src in enumerate(range(r.rows) if gu else r.positions()):
                result.append(op('enc',(sub('x' if gu else 'h',src,4*k),sub(a+'q',i,32*k),
                          sub(a+'da',i,256),sub(a+'status',i,256,64)),(k,1)))
            at=0;prev=None;bank=-1
            for expert,slots in r.jobs:
                if expert!=prev:
                    prev=expert;bank+=1
                    check(r.experts[bank]==expert,'weight index')
                    raw=sub(a+'raw',bank,stride)
                    result.append(op('dec'+fmt,(raw,sub(a+'rom'),sub(a+'w')),(k,n)))
                m=len(slots) if wide else 1
                for j in range(0,len(slots),m):
                    qrow=slots[j]//8 if gu else at+j
                    result.append(op('wide' if m==4 else 'sdnn',(sub(a+'q',qrow,32*k,m*32*k),
                           sub(a+'w'),sub(a+'p',at+j,k*n//4,m*k*n//4)),(k,n)))
                for j,dst in enumerate(slots):
                    result.append(op('fold'+fmt,(raw,sub(a+'p',at+j,k*n//4),
                         sub(a+'da',dst//8 if gu else at+j,256),sub(a+'y',dst,4*n)),(k,n)))
                at+=len(slots)
            for i in range(r.rows):
                result.append(op('combine',(sub(a+'y',i,n*32),sub('coef',i,256,64),
                      sub('h' if gu else 'y',i,16384 if gu else 8192)),(0 if gu else 1,)))
        return result
    cmds={}
    for label,num in schedule(r):
        ops=build(label=='B')
        cmd=lower(ops,list(choice.values()),caps,{0:{'kl1.sdnn','kl1.cl'}})
        check(len(cmd)==num+1 and cmd[-1]==Wait(0) and all(isinstance(z,Launch) for z in cmd[:-1]),'issue')
        cmds[label]=cmd
    check(set(reg)==set(desc) and len({t['symbol'] for t in desc.values()})==len(desc),'binding')
    return reg,cmds


def _stream(commands, pool, desc, ir):
    """Canonical Native96 verify_plan stream, with addresses relative to the arena."""
    names = {v['symbol']: ROLES.index(k) for k,v in desc.items()}
    check(len(names)==len(desc) and commands[-1]==Wait(0), 'binding')
    words = []
    for op in commands[:-1]:
        check(type(op) is Launch and op.owner==0, 'command')
        words.extend((names[op.kernel.symbol], len(op.arguments)))
        for arg in op.arguments:
            if type(arg) is int:
                words.extend((2,arg,0))
            else:
                check(arg.owner==0 and arg.allocation==pool.reservation and arg.offset%256==0,
                      'foreign view')
                ir.Access('GM',arg.offset,arg.size,pool.capacity).validate(ir.DEVICE)
                words.extend((1,arg.offset-pool.origin,arg.size))
    return sha(pack('<%dQ'%len(words), *words))


def _fits(pool, parent, count):
    check(type(pool) is Pool and type(pool.reuse_combine) is bool and
          all(type(v) is int and 0<=v<2**64 for v in
              (pool.pd,pool.generation,pool.reservation,pool.origin,pool.capacity,
               pool.address,pool.occupied,pool.pending)), 'pool')
    return (pool.pd==0 and pool.generation==parent.epoch and pool.reservation==parent.reservation and
            pool.origin%256==pool.address%256==0 and pool.address>0 and
            pool.origin+parent.capacity<=pool.capacity and pool.address+pool.capacity<=2**36 and
            (pool.address&0xffffffff)+pool.capacity<=2**32 and
            pool.occupied>=int(pool.reuse_combine) and
            pool.occupied+pool.pending+count-int(pool.reuse_combine)<=96)


def compile_block(search, shape, work, comparison, parent, approved, protected, pool,
                  *, ids, coeff, x, formats, bank, slices, desc, hardware, backend, model,
                  oracle, budget, plain, allow_xxs=False):
    """Compile both audit alternatives, no submission. The caller verifies the registry,
    individual slice digests and catalog against authenticated owner data first.
    """
    if (plain is not True or parent.layer in protected or not 4<=parent.rows<=32 or
            not 8<=parent.experts<=256 or parent.rows*32!=len(ids) or
            formats!=comparison.study.region.formats or
            ('IQ3_XXS' in formats and allow_xxs is not True) or
            not _fits(pool,parent,len(desc)) or not _eligible(ids,coeff,x,parent.experts)):
        return None
    values = tuple(v for v, in iter_unpack('<i',ids))
    r = _route(values)
    if (bank!=r.experts or type(slices) is not dict or set(slices)!=set(bank) or
            any(type(e) is not int for e in slices)):
        return None
    check(pin(model) and pin(oracle) and all(type(v) is tuple and len(v)==3 and
          all(map(pin,v)) for v in slices.values()), 'slice commitments')
    needed = set(ROLES[:4]) | {p+f for f in formats for p in ('dec','fold')}
    if set(desc)!=needed:
        return None
    for role, image in desc.items():
        sd = role in ('wide','sdnn')
        n = image['loader_bytes']
        check(type(n) is int and 0<n<=search.schedule53.DEVICE.image_bytes and
              n%(256 if sd else 64)==0 and
              (image['engine'],image['cores'],image['clusters'],image['pc'])==
              ('sdnn' if sd else 'cl',1 if sd else 16,4,0) and
              all(pin(image[key]) for key in ('elf_sha256','raw_sha256','loader_sha256')),
              'image identity')
    # Relative offsets and guards match the original callback workspace.
    views, cursor = {}, 0
    for key, size in layout(r,formats).items():
        views[key] = View(0,pool.reservation,pool.origin+cursor+256,size)
        cursor += (size+767)&~255
    if (cursor>parent.capacity or type(budget) is not int or
            ((cursor+top.PAGE-1)//top.PAGE+len(desc))*top.PAGE>budget):
        return None
    request_input = sha(ids+coeff+x)
    groups = []
    for e, slots in r.jobs:
        if len(slots)==4:
            gu, up, down = slices[e]
            activation = b''.join(x[j//8*8192:(j//8+1)*8192] for j in slots)
            groups.append(Group(slots,Region(model,'expert',formats,4,
                (sha(bytes.fromhex(gu+up)),down),sha(activation),request_input,oracle,'callback')))
    if not groups:
        return None
    # The accepted route must have one decode per bank per side and one store
    # per original slot. Neither arm can change the floating point fold.
    _, cmds = _emit(r,formats,desc,views,pool.capacity)
    arms = tuple(cmds[k] for k in 'AB')
    streams = tuple(_stream(c,pool,desc,search.schedule53) for c in arms)
    q = top.prepare(shape,work,comparison,parent,approved,protected,values,bank,tuple(groups),
                    hardware=hardware,backend=backend,inputs=request_input,oracle=oracle,
                    coefficients=sha(coeff),streams=streams,budget=budget)
    if q is None:
        return None
    p = q['layout']
    check(p['arena']==cursor and p['code']==sum(i['loader_bytes'] for i in desc.values())
          and p['bindings']==len(desc) and [len(c)-1 for c in arms]==p['calls']
          and q['scatter']==digest(r.positions()), 'layout drift')
    regions = tuple(views.items())
    manifest = digest(('iq60-native-v1',search.source,search.schedule53.REGIONS['moe'],
                       model,formats,parent,pool,regions,desc,sorted(slices.items()),q))
    references = tuple(zip(p['calls'],streams,strict=True))
    isolated = not (pool.origin or pool.reuse_combine or pool.occupied or pool.pending)
    if isolated and pool.capacity != cursor:
        return None
    return Program(q if isolated else None,pool,regions,arms,references,manifest)


def authorize(program, arm, sequence):
    """Commitment for the owner to compare. Computing this grants no permission."""
    check(type(arm) is str and arm in ('A','B') and type(sequence) is int and
          0<sequence<2**64-1, 'arm sequence')
    return digest(('iq60-verify-plan',program.manifest,program.request,program.pool,
                   program.regions,program.references,arm,sequence))


def handoff(program, arm, sequence, live, approved, claim, consume):
    """One parent-controlled synchronous verification. No late fallback or second arm.
    claim atomically validates live identity and spends the ticket on the original owner.
    consume receives the frozen expected stream, never a new runtime or queue.
    """
    if program is None or program.pool!=live:
        return None
    seal = authorize(program,arm,sequence)
    if seal!=approved:
        return None
    i = 'AB'.index(arm)
    # Pass only the normalized reference checker parameters to Native96.
    # The owner builds its own typed commands and recomputes this digest.
    expected = program.references[i]
    check(claim(live,sequence,seal) is True, 'claim refused')
    check(consume(live,sequence,arm,expected) is True, 'terminal owner failure')
    return expected
