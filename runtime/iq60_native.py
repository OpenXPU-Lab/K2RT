# SPDX-License-Identifier: Apache-2.0
"""One synchronous verification step, borrowing an existing Native17 owner.
No library load, device discovery, allocation, bind, CPU fallback or retry.
"""
from ctypes import sizeof
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re
from struct import pack, iter_unpack
from threading import get_ident
from compiler import kl1_iq_program as prog
from compiler.portfolio import check, digest, pin
from compiler.v04.commands import Launch, Wait, View
from .native17 import Native17, _check_layout
from .native import Arg, counter_delta
from . import native17


def loader_catalog():
    """Closed public IQ57 loader lineage. The actual DSO stays parent-attested."""
    path = Path(native17.__file__).resolve().parents[1]/'native/kl1/iq57/iq_owner.hpp'
    data = path.read_bytes()
    check(sha256(data).hexdigest()=='8fd607872dfd2373095eea2c0226f619aad65c733be5e9cc28c14ff30e57d28b',
          'owner source')
    body = data.split(b'constexpr const char* sha[NR]={')[1].split(b'};',1)[0]
    return dict(zip(prog.ROLES,re.findall('"([0-9a-f]{64})"',body.decode()),strict=True))


@dataclass(frozen=True)
class Target:
    provider: str       # independently attested Native96 provider digest
    cohort: str         # admitted device, SDK and owner generation context
    inventory: str      # authenticated handles and loaded images
    baseline: str       # digest of counters after owner's setup and arena verification
    slot: int           # actual logical slot in Native.buffers, not the allocation handle
    generation: int
    sequence: int
    arm: str


def inventory(native, slot):
    items = sorted((pd, name, tuple(b)) for (pd, name), b in native.kernels.items())
    return digest((slot, native.buffers[0,slot], native.extents[0,slot], items))


def counters(report):
    return {key: value for key,value in report.items()
            if key in ('allocations','releases','bindings','launches','launch_attempts','waits')
            or key.endswith('_bytes')}


def commitment(plan, target):
    """Request key only. The original owner independently approves and claims it."""
    return digest(('iq60-native96-isolated-v1', target,
                   prog.authorize(plan,target.arm,target.sequence)))


def _idle(r, layout):
    check(r['pd_mask']==1 and not any(r[k] for k in
          ('pending_mask','ambiguous_mask','failed','closing','status','sdk','release_status',
           'release_sdk','releases','copy_bytes')) and r['pinned_mask'] in (0,1)
          and r['allocations']==1+layout['bindings'] and r['bindings']==layout['bindings']
          and r['code_h2d_bytes']==r['code_d2h_bytes']==layout['code']
          and r['launch_attempts']==r['launches'], 'owner state')


def _abi(native, target, program, desc):
    """Resolve all actual handles through Native._launch_args. Verify what will be issued."""
    pool = program.pool
    index = 'AB'.index(target.arm)
    commands = program.arms[index]
    check(type(commands) is tuple and type(commands[-1]) is Wait and commands[-1]==Wait(0)
          and len(commands)-1==program.references[index][0]<2048, 'chain')
    names = {}
    handles = set()
    catalog = loader_catalog()
    for role,d in desc.items():
        name = d['symbol']
        bound = native.kernels[0,name]
        check(name not in names and name!='xdnn_i8_products' and bound.handle not in handles
              and type(bound.handle) is int and 0<bound.handle<2**64
              and bound.digest==d['loader_sha256']==catalog[role] and bound.pc==d['pc']==0
              and bound.engine==d['engine'], 'image')
        names[name] = prog.ROLES.index(role)
        handles.add(bound.handle)
    stream = sha256()
    calls = []
    for op in commands[:-1]:
        check(type(op) is Launch and op.owner==0, 'target')
        args = []
        for v in op.arguments:
            if type(v) is View:
                check(v.owner==0 and v.allocation==pool.reservation and
                      0<=v.offset and v.offset%256==0 and 0<v.size<=pool.capacity-v.offset,
                      'view')
                args.append(replace(v,allocation=target.slot))
            else:
                check(type(v) is int and 0<=v<2**32, 'scalar')
                args.append(v)
        session,pd,handle,fields,count = native._launch_args(replace(op,arguments=tuple(args)))
        symbol = op.kernel.symbol
        check(session is native.session and pd==0 and 0<count<=17 and
              native.kernels[0,symbol].handle==handle and count==len(args), 'binding')
        stream.update(pack('<QQ',names[symbol],count))
        for a,v in zip(fields,args,strict=True):
            if type(v) is View:
                check((a.kind,a.value,a.offset,a.bytes,a.reserved)==
                      (1,pool.reservation,v.offset,v.size,0),'resolved pointer')
                value = a.offset-pool.origin
            else:
                check((a.kind,a.value,a.offset,a.bytes,a.reserved)==(2,v,0,0,0),'resolved scalar')
                value = a.value
            stream.update(pack('<QQQ',a.kind,value,a.bytes))
        calls.append((handle,bytes(fields)))
    check(stream.hexdigest()==program.references[index][1], 'native stream')
    return tuple(calls)


class Verification:
    """Owner-private one-use adapter. Never accept policy callbacks from a request.
    The existing parent authenticates loader lineage, live weights and the receipt,
    controls the global claim ledger, and retains resources through failure.
    """
    def __init__(self, native, target, key, *, current, claim, retire, poison):
        _check_layout()
        check(type(native) is Native17 and native.session.value and native.owner_thread==get_ident()
              and native.mixed is True and native.sdnn is True and native.overlap is False
              and native.arg_slots==17, 'native owner')
        check(type(target) is Target and all(map(pin, (target.provider,target.cohort,
              target.inventory,target.baseline,key))) and type(target.slot) is int
              and 0<=target.slot<2**64 and type(target.generation) is int
              and 0<target.generation<2**64 and all(map(callable,(current,claim,retire,poison))), 'target')
        self._native = native
        self._identity = native.session.value, native.open_epoch, native.owner_thread
        self._target = target
        self._key = key
        self._current,self._claim,self._retire = current,claim,retire
        self._poison = poison
        self._state = 'fresh'

    def _live(self, p):
        n,t = self._native,self._target
        check(self._state=='checking' and (n.session.value,n.open_epoch,get_ident())==self._identity
              and n.owner_thread==get_ident() and p.generation==t.generation and p.pd==0 and
              not (p.origin or p.occupied or p.pending or p.reuse_combine) and
              n.buffers=={(0,t.slot):p.reservation} and n.extents=={(0,t.slot):p.capacity}
              and inventory(n,t.slot)==t.inventory and self._current(n,t,self._key) is True
              and self._state=='checking', 'stale owner')

    def run(self, compiler_inputs):
        """No success status may be converted to approval. All errors are terminal here."""
        if self._state!='fresh':
            self._state='failed'
            raise ValueError('consumed')
        self._state='checking'
        try:
            n,t = self._native,self._target
            # compiler_inputs is an owner-built mapping, not an untrusted object or function table.
            p = prog.compile_block(**compiler_inputs)
            check(p is not None and p.request is not None and
                  commitment(p,t)==self._key, 'unapproved callback')
            self._live(p.pool)
            q = p.request
            check(q['hardware']==t.cohort and q['registration']==compiler_inputs['parent'].registration
                  and len(n.kernels)==q['layout']['bindings'], 'scope')
            calls = _abi(n,t,p,compiler_inputs['desc'])
            region = {k:replace(v,allocation=t.slot) for k,v in p.regions}
            x,c = compiler_inputs['x'],compiler_inputs['coeff']
            check(prog.sha(compiler_inputs['ids']+c+x)==q['inputs'], 'input drift')
            padded = b''.join(c[i:i+32]+bytes(224) for i in range(0,len(c),32))
            before = n.report()
            _idle(before,q['layout'])
            check(digest(counters(before))==t.baseline and
                  before['h2d_bytes']>=p.pool.capacity and before['d2h_bytes']>=p.pool.capacity,
                  'unverified setup')
            self._live(p.pool)

            def take(live,seq,seal):
                return self._claim(n,t,self._key) is True

            def issue(live,seq,arm,expected):
                self._live(live)
                for handle,buf in calls:
                    size = len(buf)//sizeof(Arg)
                    n.call('validate_launch',n.session,0,handle,(Arg*size).from_buffer_copy(buf),size)
                    check(self._state=='checking','reentrant validation')
                self._live(live)
                middle = n.report()
                _idle(middle,q['layout'])
                check(counters(middle)==counters(before), 'validation side effect')
                self._live(live)
                n.upload(region['x'],x)
                n.upload(region['coef'],padded)
                for key in ('gstatus','dstatus'):
                    n.upload(region[key],b'\xa5'*region[key].size)
                self._live(live)
                for handle,buf in calls:
                    size = len(buf)//sizeof(Arg)
                    n.execution_calls += 1
                    n.call('launch',n.session,0,handle,(Arg*size).from_buffer_copy(buf),size)
                    check(self._state=='checking','reentrant issue')
                n.execution_calls += 1
                n.call('wait',n.session,0)
                status = n.download(region['gstatus'])+n.download(region['dstatus'])
                out = n.download(region['y'])
                after = n.report()
                _idle(after,q['layout'])
                delta = counters(counter_delta(before,after))
                want = dict.fromkeys(delta,0)
                m = q['rows']
                want.update(launches=expected[0],launch_attempts=expected[0],waits=1,
                            h2d_bytes=m*10752,d2h_bytes=m*10496)
                check(delta==want, 'counter audit')
                check(status==(bytes([1])+bytes(63)+b'\xa5'*192)*(9*m), 'encode status')
                check(len(out)==8192*m and prog.sha(out)==q['oracle'] and
                      all((v&0x7fffffff)<0x7f800000 for v, in iter_unpack('<I',out)), 'output')
                self._live(live)
                # The owner must independently check the guarded arena and retire the claim.
                check(self._retire(n,t,self._key,delta) is True and self._state=='checking',
                      'owner audit')
                return True

            result = prog.handoff(p,t.arm,t.sequence,p.pool,
                                  prog.authorize(p,t.arm,t.sequence),take,issue)
            check(result is not None and self._state=='checking','no late miss')
            self._state='spent'
            return result
        finally:
            if self._state!='spent':
                self._state='failed'
                self._poison(self._native,self._target,self._key)
