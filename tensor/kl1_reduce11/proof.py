# SPDX-License-Identifier: Apache-2.0
"""Linked-image command replay for the two separately scoped exact K32 routes."""
from hashlib import sha256
from pathlib import Path

from compiler.v04.reduce11 import EXACT_TREE, SHARED_SCALE, compact_spans
from tensor.kl1_flow9 import proof as base
from tensor.kl1_isa8.admission import admit_linked, decode, require


def _buffer_spans(shape,pointers):
    lengths = compact_spans(shape)
    covered = []
    for start,size in zip(pointers,lengths,strict=True):
        base.dma_span(start,size)
        covered.append((start,start+size))
    covered.sort()
    require(all(a[1]<=b[0] for a,b in zip(covered,covered[1:])), "candidate GM regions overlap")
    return lengths


def _tree_events(shape,pointers,cluster,lane):
    ordered = (*shape[:4],1)
    if lane != 5:
        yield from base.timeline(ordered,"f16",pointers,cluster,lane,activation_layout="compact")
        return
    m,n,g,_,_ = shape
    temp = 40960
    for step in range(n//128+5):
        yield ("sync",())
        tile = step-3
        if not 0<=tile<n//128:
            continue
        product = (tile%2)*8192
        scale = 16384+(tile%3)*8192
        for val,sel in ((0,10),(0,0),(16,1),(2*m*g,2)):
            yield (3,"ew_cfg",(val,0,0,sel))
        yield (3,"ewcoeff_cfg",(0,0,base.ONE,0))
        yield (3,"dsmul",(temp,product,scale,1))
        yield (3,"ewcoeff_cfg",(base.ONE,base.ONE,0,0))
        count = g
        while count>1:
            half = count//2
            yield (3,"ew_cfg",(2*m*half,0,0,2))
            yield (3,"dsmadd",(temp,temp,temp+128*m*(count-half),1))
            count = (count+1)//2
        yield (3,"ew_cfg",(2*m,0,0,2))
        yield (3,"ewcoeff_cfg",(base.ONE,0,0,0))
        yield (3,"dsmadd",((tile%2)*4096,temp,temp,0))
    yield ("sync",())


def _walk_shared(code,frame,shape,pointers,cluster,lane):
    params = (cluster,base.CLUSTERS,base.CORES,
              *(word for p in pointers for word in (p & base.MASK,p >> 32)),*shape)
    registers, local, events = {"zero":0}, {}, []
    pc,engine,fenced,pending = 0,None,False,False
    engines = dict(base.ENGINES,mm_acc=(2,))

    def value(name):
        return registers[name] if name[0].isalpha() else int(name,0)

    def store(name,word):
        if name!="zero":
            registers[name] = word & base.MASK

    def address(operand):
        offset,register = operand.removesuffix(")").split("(")
        location = value(register)+int(offset,0)
        require(base.STACK_TOP-frame<=location<base.STACK_TOP and location%4==0,"candidate LM stack extent")
        return location

    for _ in range(500000):
        require(pc in code,"candidate branch outside KERNEL")
        op,args = code[pc]
        next_pc = pc+4
        if op=="ret":
            require(engine is None and registers.get("sp")==base.STACK_TOP,"candidate engine or LM still live")
            return events
        if op in base.BRANCH:
            if base.BRANCH[op](value(args[0]),value(args[1])):
                next_pc = pc+value(args[2])
        elif op=="j":
            next_pc = pc+value(args[0])
        elif op=="load_param":
            index = value(args[1])
            require(0<=index<len(params),"candidate parameter index")
            store(args[0],params[index])
        elif op=="core_id":
            store(args[0],lane)
        elif op=="lw_lm":
            store(args[0],local[address(args[1])])
        elif op=="sw_lm":
            local[address(args[1])] = value(args[0])
        elif op=="lock":
            require(engine is None and 0<=value(args[1])<=7,"candidate engine lock")
            engine,fenced = value(args[1]),False
        elif op=="xfence":
            require(engine is not None,"candidate fence without lock")
            fenced,pending = True,False
        elif op=="unlock":
            require(engine==value(args[1]) and fenced,"candidate unlock without fence")
            engine = None
        elif op in engines:
            require(engine in engines[op],"candidate engine ownership")
            if op in ("dsmul","dsmadd"):
                require(not pending,"candidate EW dependency crosses fence")
                pending = True
            events.append((engine,op,tuple(map(value,args))))
            fenced = False
        elif op=="sync":
            require(engine is None,"candidate barrier with live engine")
            events.append(("sync",()))
        elif op=="rset":
            require(pc==4 and args==("zero",),"candidate register reset")
        elif op=="andi" and args[0]=="zero" and args[2]=="0":
            pass
        else:
            store(args[0],base.SCALAR[op](value(args[1]),value(args[2])))
        pc = next_pc
    raise ValueError("candidate scalar replay exceeded its bound")


def _shared_events(shape,pointers,cluster,lane):
    ordered = (*shape[:4],1)
    if lane in (0,2,6,7):
        yield from base.timeline(ordered,"f16",pointers,cluster,lane,activation_layout="compact")
        return
    m,n,g,mode,_ = shape
    dx,dw = (16 if mode==19 else 32),(32 if mode==16 else 16)
    _,_,ps,_ = pointers
    for step in range(n//128+5):
        yield ("sync",())
        tile = step-base.LANE_DELAY[lane]
        if not 0<=tile<n//128:
            continue
        col,slot = cluster*32+tile*128,tile%2
        product,scale = slot*8192,16384+(tile%3)*8192
        if lane==1:
            yield from base.dma_read(6,ps+col*2,64,product,256,16)
        elif lane==3:
            yield from base.ds_config(1,32,2)
            for row in range(m):
                for b in range(2):
                    yield (1,"shuffle_coa",(1,product+b*64,scale+(b*m+row)*64,4))
        elif lane==4:
            for cfg in ((0,1,0,2),(0,base.ONE,0,1),(m,32,m,0)):
                yield (2,"mm_cfg",cfg)
            for i in range(g):
                yield (2,"mm_acc" if i else "mm",(product,i*32*dx,slot*32768+i*32*dw,mode))
        else:
            for cfg in ((0,0,0,10),(0,0,0,0),(16,0,0,1),(2*m,0,0,2)):
                yield (3,"ew_cfg",cfg)
            yield (3,"ewcoeff_cfg",(0,0,base.ONE,0))
            yield (3,"dsmul",(slot*4096,product,scale,0))
    yield ("sync",())


def _load_shared(folder,identity):
    elf,image,ir,listing = ((folder/f"block.{ext}").read_bytes() for ext in ("elf","bin","ll","asm"))
    listing = base.normalize_listing(listing)
    require(tuple(sha256(b).hexdigest() for b in (elf,image,ir,listing))==identity,"shared linked artifact SHA differs")
    text = listing.decode("ascii")
    admit_linked(elf,text,image=image)
    return image,text


def verify(first,second,shape,*,shared_identity=None,pointers=base.DEFAULT_BASES):
    """Prove each cluster/lane and GM region of one physical shape from two builds."""
    shape = tuple(shape)
    lengths = _buffer_spans(shape,pointers)
    first,second = Path(first),Path(second)
    require(first.is_dir() and second.is_dir() and not first.samefile(second),"distinct build directories")
    if shape[-1]==EXACT_TREE:
        identity = base.BUILDS["compact"]
        require(base.digest(Path(base.__file__).with_name(identity.source).read_bytes())==identity.source_sha256,
                "compact tree source SHA differs")
        a,_,_ = base.load_build(first,identity)
        b,_,_ = base.load_build(second,identity)
        require(a==b,"compact tree builds differ")
        _,image,_,listing = a
        decoded = decode(image,listing,section="KERNEL")
        base.require_mac_words(decoded)
        code,frame = base.program(decoded)
        walk,timeline = base.walk,_tree_events
    elif shape[-1]==SHARED_SCALE:
        require(shared_identity is not None,"pinned shared-scale image required")
        image,listing = _load_shared(first,shared_identity)
        require((image,listing)==_load_shared(second,shared_identity),"shared-scale builds differ")
        decoded = decode(image,listing,section="KERNEL")
        code = {}
        for pc,row in decoded.items():
            word = int.from_bytes(bytes.fromhex(row["bytes"]),"little")
            op = row["op"]
            encoding = base.MAC_OPCODE.get(word & base.MAC_MASK)
            require(encoding==(op if op in base.MAC_NAMES else None),"candidate opcode and decoder disagree")
            operands = row["operands"].partition("<")[0].strip()
            args = tuple(value.strip() for value in operands.split(",")) if operands else ()
            if encoding is not None:
                selector = int(args[-1],0)
                require((word & base.SELECTOR_MASK)>>6==selector and selector in
                        ((0,1,2) if encoding=="mm_cfg" else (16,18,19)),"candidate MAC selector")
            require(op in base.KNOWN or op=="mm_acc","unrecognized candidate instruction")
            code[pc] = (op,args)
        op,args = code[12]
        require(op=="addi" and args[:2]==("sp","sp"),"candidate LM prologue")
        frame = -int(args[2],0)
        require(0<frame<=256 and frame%4==0,"candidate LM frame bound")
        walk,timeline = _walk_shared,_shared_events
    else:
        raise ValueError("new route requires order 2 or 3")
    events = 0
    for cluster in range(base.CLUSTERS):
        for lane in range(base.CORES):
            actual = walk(code,frame,shape,pointers,cluster,lane)
            expected = tuple(timeline(shape,pointers,cluster,lane))
            require(len(actual)==len(expected),f"candidate event count for cluster {cluster}, lane {lane}")
            for i,(seen,wanted) in enumerate(zip(actual,expected,strict=True)):
                require(seen==wanted,f"candidate cluster {cluster}, lane {lane}, event {i}: {seen} != {wanted}")
            events += len(actual)
    return dict(shape=shape,image_sha256=base.digest(image),image_bytes=len(image),events=events,spans=lengths)
