# SPDX-License-Identifier: Apache-2.0
"""Emit checked constants for the existing Native96 owner, without execution authority."""
from hashlib import sha256
from struct import pack, unpack
from . import kl1_iq_blocks as blocks
from .portfolio import check, pin

_IDS = {'IQ2_S':22,'IQ3_XXS':18}


def number(i):
    check(type(i) is int and 0 <= i < 2**64, 'unsigned')
    return str(i)+'ULL'


def nums(items):
    return '{'+','.join(map(number,items))+'}'


def quote(h):
    check(pin(h), 'identity')
    return '"'+h+'"'


def emit(a, partition, records, **owner):
    """Private static preparation only. Never call in the inference loop."""
    pair = blocks.query(a,partition,records,**owner)
    if pair is None:
        return None
    return _projection(a, pair, owner)


def _projection(a, pair, owner):
    seq,wire = pair
    p = a['parent']
    formats = a['formats']
    check(formats in (('IQ2_S','IQ2_S'),('IQ2_S','IQ3_XXS'),('IQ3_XXS','IQ3_XXS'))
          and len(seq.slots)==8*p.rows and seq.identity==owner['expected'], 'projection')
    ids = unpack('<%di'%len(seq.slots),a['ids'])
    header = (p.layer,p.rows,p.experts,*map(_IDS.get,formats),p.epoch,p.reservation,p.capacity)
    lines = ['projection.header='+nums(header)+';',
             'projection.identity='+quote(seq.identity)+';',
             'projection.session='+quote(owner['session'])+';',
             'projection.sequence='+number(owner['sequence'])+';',
             'projection.slot='+number(owner['slot'])+';']
    windows = []
    for i,(block,rec,(fields,words,route)) in enumerate(zip(seq.blocks,seq.records,wire,strict=True)):
        calls,stream = rec.state.stream
        lo,hi = 8*block.row,8*(block.row+block.m)
        ordered = sorted(range(lo,hi),key=ids.__getitem__)
        check(len(fields)==107 and fields[8:10]==(owner['sequence']+i,owner['slot']) and
              rec.state.bank==block.bank and len(block.sizes)==20 and
              sha256(pack('<%dQ'%len(words),*words)).hexdigest()==stream,'native stream')
        for partial,j in enumerate(ordered):
            check(seq.slots[j]==blocks.Slot(i,j-lo,ids[j],partial),'original slot')
        fields = [number(block.row),number(block.m),number(block.wide),nums(block.bank),
                  nums(block.sizes),number(block.size)]
        windows.append('{{'+','.join(fields)+'},'+number(calls)+','+
                       quote(route)+','+quote(stream)+'}')
    lines.append('projection.windows={'+','.join(windows)+'};')
    lines.append('projection.slots={'+','.join(nums((s.block,s.local,s.expert,s.partial))
                                               for s in seq.slots)+'};')
    return ('\n'.join(lines)+'\n').encode('ascii')


def emit_seal(a, partition, records, *, graph_approved, **owner):
    """Offline, separate whole-graph approval from each local block lease."""
    pair = blocks.query(a,partition,records,**owner)
    if pair is None or not graph_approved:
        return None
    return _seal(a, pair, graph_approved)


def _seal(a, pair, graph_approved):
    from .kl1_iq_lease import lower
    seq,wire = pair
    descriptor = lower(a['work'],a['comparison'],a['parent'],graph_approved)
    if descriptor is None:
        return None
    domains = seq.records[0].state.domain
    check(len(descriptor)==96 and len(domains)==2 and all(len(d)==5 for d in domains),'domain')
    lines = ['seal.wire='+nums(descriptor)+';',
             'seal.identity='+quote(seq.identity)+';',
             'seal.domains={{'+','.join(map(nums,domains))+'}};',
             'seal.input={'+','.join(quote(sha256(a[k]).hexdigest())
                                    for k in ('ids','coeff','x'))+'};']
    parts = []
    for rec,(_,words,route) in zip(seq.records,wire,strict=True):
        e = rec.approved
        proof = ','.join(quote(x) for x in (e.application,e.session,e.subject,e.key))
        gold = ','.join(map(quote,rec.source.gold))
        calls,stream = rec.state.stream
        check(0<calls<2048 and 14*calls<=len(words)<=20*calls and
              sha256(pack('<%dQ'%len(words),*words)).hexdigest()==stream,'program')
        parts.append('{{'+proof+'},{'+gold+'},'+quote(route)+','+quote(stream)+','+
                     str(len(words))+','+str(calls)+'}')
    lines.append('seal.parts={'+','.join(parts)+'};')
    return ('\n'.join(lines)+'\n').encode('ascii')


def _group(pair, sequence, slot):
    seq, wire = pair
    check(seq.price is None and len(wire) == len(seq.blocks), 'unpriced owner group')
    out=['group.identity='+quote(seq.identity)+';',
         'group.tickets.resize(%d);'%len(seq.blocks)]
    for i,(b,r,(fields,words,route)) in enumerate(zip(seq.blocks,seq.records,wire,strict=True)):
        e=r.approved
        calls,stream=r.state.stream
        check(len(fields)==107 and len(r.source.gold)==20 and b.bank==r.state.bank and
                fields[8:10]==(sequence+i,slot) and fields[1]==b.m and
                0<calls<2048 and 14*calls<=len(words)<=20*calls and
                sha256(pack('<%dQ'%len(words),*words)).hexdigest()==stream, 'invalid owner projection')
        # Bank entries carry global expert IDs. Commands index their local ordinal.
        out+=['{','auto& t=group.tickets.at(%d);'%i,
              't.fields='+nums(fields)+';',
              't.block.row=%d;t.block.m=%d;t.block.wide=%d;t.block.size=%dULL;'%(b.row,b.m,b.wide,b.size),
              't.block.bank='+nums(b.bank)+';','t.block.bytes='+nums(b.sizes)+';',
              't.evidence={'+','.join(quote(v) for v in (e.application,e.session,e.subject,e.key))+'};',
              't.gold={'+','.join(map(quote,r.source.gold))+'};',
              't.route='+quote(route)+';t.sha='+quote(stream)+';',
              'static constexpr std::uint64_t program[]='+nums(words)+';',
              'attach(t,%d,%d,program);'%(i,calls),'}']
    return ('\n'.join(out)+'\n').encode('ascii')


def emit_bundle(a, partition, records, *, graph_approved, **owner):
    """One query for seal, slot projection and typed group in that order.

    For offline preparation with immutable data from the same owner snapshot.
    No partial include is returned on an absent record or whole-graph lease.
    """
    if not graph_approved:
        return None
    pair = blocks.query(a, partition, records, **owner)
    if pair is None:
        return None
    seal = _seal(a, pair, graph_approved)
    if seal is None:
        return None
    return (seal + _projection(a, pair, owner)
            + _group(pair, owner['sequence'], owner['slot']))
