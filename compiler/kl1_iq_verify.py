# SPDX-License-Identifier: Apache-2.0
"""Export the original Native96 stream words. Produces no authorization."""
from hashlib import sha256
from struct import pack
from .kl1_iq_program import ROLES, Program
from .portfolio import check
from .v04.commands import Launch, Wait, View


def reference(program, desc, arm, expected):
    """expected is an independent (launches, digest) from the admitted owner.
    Returned uint64 words must be held immutable by the parent throughout invoke.
    """
    check(type(program) is Program and arm in ('A','B') and
          type(expected) is tuple and len(expected)==2 and type(expected[0]) is int and
          expected==program.references['AB'.index(arm)], 'unregistered reference')
    pool=program.pool
    commands=program.arms['AB'.index(arm)]
    check(pool.pd==0 and 0<expected[0]<2048 and len(commands)==expected[0]+1 and
          type(commands[-1]) is Wait and commands[-1]==Wait(0),'wait')
    by_name={d['symbol']:ROLES.index(role) for role,d in desc.items()}
    check(len(desc)==len(by_name),'symbols')
    words=[]
    for cmd in commands[:-1]:
        check(type(cmd) is Launch and cmd.owner==0 and cmd.kernel.symbol in by_name,'target')
        role=by_name[cmd.kernel.symbol]
        ptrs=4 if role in (0,5,7) else 3
        kinds=(1,)*ptrs+(2,)*(1 if role==3 else 2)
        check(cmd.kernel.kinds==kinds and len(cmd.arguments)==len(kinds) and
              cmd.kernel.cluster_count==4 and cmd.kernel.core_count==(1 if role in (1,2) else 16),
              'ABI')
        words.extend((role,len(kinds)))
        for kind,v in zip(kinds,cmd.arguments,strict=True):
            if kind==1:
                check(type(v) is View and v.owner==0 and v.allocation==pool.reservation and
                      v.offset>=pool.origin and v.offset%256==0 and 0<v.size<=pool.capacity-v.offset,
                      'slot')
                words.extend((1,v.offset-pool.origin,v.size))
            else:
                check(type(v) is int and 0<=v<2**32,'scalar')
                words.extend((2,v,0))
    check(sha256(pack('<%dQ'%len(words),*words)).hexdigest()==expected[1],'source stream')
    return tuple(words)
