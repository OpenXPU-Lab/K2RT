"""Static peer placement for immutable matrix panels on independent address spaces.

Operate after shape lowering. Only complete, explicitly typed panels can migrate.
A batch of adjacent independent consumers can reuse one peer activation. Each
domain executes in order, their streams join before the first dependent read.
"""
from dataclasses import replace
from .commands import Copy, Launch, Wait, View, check_launch, check_view, overlaps
from .q8_panel import Packing, PanelShape


def need(condition, message):
    if not condition:
        raise ValueError(message)


def align(v):
    return (v + 63) & -64


def partition(steps, capacities, weights, packing, kernels, max_terms, *, mode="parallel", peer=1, min_peer_bytes=0,
              shared_scales=False, panel_gather=None):
    """Compile from a single-owner linear program; no input command is mutated.

    The three modes use identical placement. Serial isolates overlap; parallel
    permits both queues to run; fuse also packs compatible peer siblings.
    """
    need(mode in ("serial", "parallel", "fuse", "tile"), "unknown scheduling contract")
    if panel_gather is not None:
        from .panel_gather20 import admitted_panels, direct_destination, split

        need(mode == "fuse", "paired panel gather requires fused placement")
    need(len({pd for pd, _ in capacities}) == 1 and peer in (0, 1), "single source owner required")
    owner = next(iter(capacities))[0]
    need(owner != peer and steps and weights and packing, "invalid peer placement")
    constants = {w.view: w for w in weights}
    panels = {p.destination: p for p in packing}
    need(len(constants) == len(weights) and len(panels) == len(packing) and
         all(p.source == p.destination and p.source in constants for p in packing), "exclusive packed constants required")
    slot = weights[0].view.allocation
    original = sorted(constants, key=lambda v: v.offset)
    need(all(w.owner == owner and w.allocation == slot for w in original) and
         not any(overlaps(a,b) for a,b in zip(original,original[1:])), "dedicated immutable arena required")
    for view in original:
        check_view(view, capacities, alignment=64)
    for step in steps:
        need(not any(v.allocation == slot for v in step.io.values()), "immutable arena contains graph IO")

    def eligible(c):
        if not isinstance(c, Launch) or c.kernel not in kernels:
            return False
        w, x, y, n, k, t, pitch = c.arguments
        return (w in panels and panels[w].shape == PanelShape(n,k) and pitch == n and
                x.size == t*k*4 and y.size == t*n*4 and x.allocation != slot and y.allocation != slot and
                not overlaps(x, y))

    def batches(commands):
        need(isinstance(commands[-1], Wait) and commands[-1].owner == owner and
             all(isinstance(c, Launch) and c.owner == owner for c in commands[:-1]), "expected a single tail fence")
        i = 0
        while i < len(commands)-1:
            c = commands[i]
            j = i + 1
            if eligible(c):
                while eligible(commands[j]):
                    d = commands[j]
                    if (d.kernel != c.kernel or d.arguments[1] != c.arguments[1] or
                            d.arguments[4:6] != c.arguments[4:6] or
                            any(overlaps(d.arguments[2], prev.arguments[2]) for prev in commands[i:j])):
                        break
                    j += 1
            yield commands[i:j]
            i = j

    schedule = [list(batches(step.commands)) for step in steps]
    # One location per immutable span across all calls. A peer transfer never
    # replaces a source needed elsewhere: inconsistent schedules are rejected.
    # A second launch stream costs a join, two or more copies, and another
    # activation scan. Below the calibrated transfer cutoff keep siblings
    # together. Only immutable weight bytes count, independent of row count.
    need(type(min_peer_bytes) is int and min_peer_bytes>=0,"invalid peer threshold")
    def keep_group(group):
        return (len(group)>1 and min_peer_bytes and
                sum(op.arguments[0].size for op in group[1:])<min_peer_bytes)
    strategy = {}
    for groups in schedule:
        for group in groups:
            for index, c in enumerate(group):
                if eligible(c):
                    w, x, y, n, k, t, pitch = c.arguments
                    cut = n
                    if index:
                        cut = n if keep_group(group) else 0
                    elif len(group) == 1 and ((t == 1 and n >= 4096) or
                                              (mode=="tile" and n>=2048 and n%64==0)):
                        if t>1 and mode!="tile":
                            raise ValueError("multirow striping requires measured gather")
                        # Number of output groups per full wave is 4*16.
                        cut = ((n + 63) // 64) * 32
                    need(strategy.setdefault(w,cut) == cut, "inconsistent residency across calls")
    need(set(strategy) == set(panels), "subset or tiled constant needs another schedule")
    sizes = {owner:0, peer:0}
    locations, new_weights, packed = {}, [], []
    for v in original:
        if v in panels:
            p = panels[v]
            need(v.size == p.shape.bytes, "packed shape mismatch")
            n, k = p.shape.outputs,p.shape.inputs
            cut = strategy[v]
            pieces = [(owner,cut,0),(peer,n-cut,cut*k//32*34)]
        else:
            pieces = [(owner,None,0)]
        for pd, width, offset in pieces:
            if width == 0:
                continue
            size = v.size if width is None else width*k//32*34
            view = View(pd,slot,align(sizes[pd]),size)
            sizes[pd] = view.offset + size
            locations[v,pd] = view
            if shared_scales and width is not None and width<n:
                from .split import SplitWeight
                new_weights.append(SplitWeight(constants[v].file_offset,view,v,p.shape,0 if pd==owner else cut,width))
            else:
                new_weights.append(replace(constants[v], view=view, file_offset=constants[v].file_offset+offset))
            if width is not None:
                packed.append(Packing(view,view,PanelShape(width,k)))
    need(sizes[peer] and sum(w.view.size for w in new_weights) == sum(w.view.size for w in weights),
         "empty peer or constant payload mismatch")
    caps = dict(capacities)
    for pd,size in sizes.items():
        caps[pd,slot] = align(size)
    scratch_slot = slot + 1
    scratch = 0
    receive_slot = max(allocation for _, allocation in caps) + 1
    receive_bytes = 0

    def receive(targets, rows):
        nonlocal receive_bytes
        direct = direct_destination(targets, rows)
        if direct is not None:
            return direct, ()
        view = View(owner, receive_slot, 0, sum(target.size for target in targets))
        placeholder = view.size - targets[0].size // rows
        unused = tuple(replace(view, offset=view.size + i*placeholder, size=placeholder) for i in range(3))
        receive_bytes = max(receive_bytes, unused[-1].offset + unused[-1].size)
        return view, tuple(split(view, targets, rows, unused))

    def home(c):
        args = []
        for v in c.arguments:
            if isinstance(v,View) and v.allocation == slot:
                need((v,owner) in locations and locations[v,owner].size == v.size, "mutable, partial or moved alias")
                v = locations[v,owner]
            args.append(v)
        return replace(c,arguments=tuple(args))

    def program(groups):
        nonlocal scratch
        out = []
        pending = False
        gathered = dict(local=0, bridge=0, split_launches=0)
        for group in groups:
            c = group[0]
            if keep_group(group):
                local = tuple(map(home, group))
                if panel_gather is not None and admitted_panels(local):
                    first, second = local[1:]
                    w, x, y, n, k, rows, pitch = first.arguments
                    other, _, other_y, width, _, _, _ = second.arguments
                    need(w.offset + w.size == other.offset and (w.owner, w.allocation) == (other.owner, other.allocation),
                         "local panel gather requires adjacent immutable spans")
                    need((n + width)*k*rows <= max_terms, "local panel gather exceeds the original term limit")
                    extent, scatters = receive((y, other_y), rows)
                    summed = replace(w, size=w.size + other.size)
                    out.extend((local[0], replace(first, arguments=(summed, x, extent, n+width, k, rows, pitch+width)), *scatters))
                    gathered["local"] += 1
                    gathered["split_launches"] += len(scatters)
                else:
                    out.extend(local)
                pending = True
                continue
            if not eligible(c) or (len(group)==1 and strategy[c.arguments[0]]==c.arguments[3]):
                out.append(home(c))
                pending = True
                continue
            w,x,y,n,k,t,pitch = c.arguments
            cut = strategy[w]
            left = replace(c,arguments=(locations[w,owner],x,replace(y,size=((t-1)*pitch+cut)*4),cut,k,t,pitch))
            remote_x = View(peer,scratch_slot,0,x.size)
            offset = align(x.size)
            if pending:
                out.append(Wait(owner))
                pending = False
            out.extend([Copy(x,remote_x),left])
            if mode == "serial":
                out.append(Wait(owner))
            targets = [(locations[o.arguments[0],peer],o.arguments[2],o.arguments[3]) for o in group[1:]]
            if not targets:
                targets = [(locations[w,peer], replace(y,offset=y.offset+cut*4,size=((t-1)*pitch+n-cut)*4),n-cut)]
            width = sum(m for _,_,m in targets)
            can_merge = (mode in ("fuse","tile") and len(targets)>1 and width*k*t <= max_terms and
                         all(a.offset+a.size==b.offset for (a,_,_),(b,_,_) in zip(targets,targets[1:])))
            gather = panel_gather is not None and admitted_panels(group)
            need(not gather or can_merge, "peer panel gather requires adjacent immutable spans within the term limit")
            copies, scatters = [], ()
            chunks = [targets] if can_merge else [[z] for z in targets]
            for chunk in chunks:
                cols = sum(m for _,_,m in chunk)
                weight = replace(chunk[0][0],size=sum(v.size for v,_,_ in chunk))
                result = View(peer,scratch_slot,offset,cols*t*4)
                out.append(Launch(peer,c.kernel,(weight,remote_x,result,cols,k,t,cols)))
                offset = align(offset+result.size)
                if gather:
                    destination, scatters = receive(tuple(dest for _, dest, _ in chunk), t)
                    copies.append(Copy(result, destination))
                    gathered["bridge"] += 1
                    gathered["split_launches"] += len(scatters)
                    continue
                col = 0
                for _,dest,m in chunk:
                    if cols==m and dest.size==result.size:
                        copies.append(Copy(result,dest))
                    else:
                        for row in range(t):
                            stride = pitch if len(group)==1 else m
                            copies.append(Copy(replace(result,offset=result.offset+4*(row*cols+col),size=m*4),
                                               replace(dest,offset=dest.offset+4*row*stride,size=m*4)))
                    col += m
            scratch = max(scratch,offset)
            if mode != "serial":
                out.append(Wait(owner))
            out.append(Wait(peer))
            out.extend(copies)
            out.extend(scatters)
            pending = bool(scatters)
        if pending:
            out.append(Wait(owner))
        if panel_gather is not None:
            panel_gather.append(gathered)
        return tuple(out)

    result = tuple(replace(step,commands=program(groups)) for step,groups in zip(steps,schedule,strict=True))
    caps[peer,scratch_slot] = scratch
    if receive_bytes:
        caps[owner, receive_slot] = align(receive_bytes)
    if panel_gather is not None:
        need(any(row["local"] or row["bridge"] for row in panel_gather), "no admitted panels for gather")
    need(all(0 < size <= (1 << 32)-64 for size in caps.values()),"arena exceeds device aperture")
    for step in result:
        pending = set()
        for cmd in step.commands:
            if isinstance(cmd,Launch):
                check_launch(cmd,cmd.kernel,caps)
                pending.add(cmd.owner)
            elif isinstance(cmd,Wait):
                need(cmd.owner in pending,"spurious wait")
                pending.remove(cmd.owner)
            elif isinstance(cmd,Copy):
                need(not pending and cmd.source.size==cmd.destination.size and
                     cmd.source.owner!=cmd.destination.owner,"invalid cross-domain transfer")
                for v in (cmd.source,cmd.destination):
                    check_view(v,caps,alignment=64)
            else:
                raise ValueError("unexpected command")
        need(not pending,"missing queue join")
    return result,caps,tuple(new_weights),tuple(packed)
