# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual Native17 types and registration without a DSO or session."""
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import sys

from compiler.v04.commands import BUFFER, View
from runtime.native import U64
from runtime.native17 import Image17, Native17
import radix46b as route
import verify_roles


class Recorder(Native17):
    def __init__(self):
        self.mixed, self.kernels, self.session = True, {}, None
        self.seen = []

    def call(self, operation, session, domain, image, blob, size, handle):
        key, pd, payload = self.expected
        row = verify_roles.roles()[key]
        rec = c.cast(image, c.POINTER(Image17)).contents
        assert session is None and domain == pd
        assert c.sizeof(rec)==56 and rec.symbol.decode()==row["entry"]
        assert operation == ("bind" if row["engine"]=="cl" else "bind_sd")
        assert [rec.clusters,rec.cores]==row["grid"] and rec.pc==0
        assert c.string_at(blob,size)==payload
        assert rec.sha256.decode()==sha256(payload).hexdigest()==row["loader_sha256"]
        assert rec.arg_count==len(row["arguments"])
        assert list(rec.kinds)==[BUFFER]*rec.arg_count+[0]*(17-rec.arg_count)
        self.seen.append((domain,key))
        c.cast(handle,c.POINTER(U64))[0]=len(self.seen)


def reject(fn):
    try:
        fn()
    except ValueError:
        return 1
    raise AssertionError("invalid input accepted")


def check(build):
    if not __debug__:
        raise RuntimeError("assertions required")
    n=Recorder()
    rejected=0
    for front in (True,False):
        sizes,_=route.contract(front,"normal10")
        for pd in (0,1):
            views={k:View(pd,i,256,size) for i,(k,size) in enumerate(sizes.items(),1)}
            caps={(pd,v.allocation):v.size+512 for v in views.values()}
            bases={pair:(pair[1]<<26) for pair in caps}
            def trial(b=bases,v=views):
                return route.check_addresses(v,caps,pd,b,front=front,layout="normal10")
            enc, mac=trial()
            rejected+=reject(lambda:route.projection(views,caps,pd,front=front,layout="original"))
            x,q,s,g,w,m,y=[views[name] for name in sizes]
            assert enc.arguments==(x,q,s,g) and mac.arguments==(y,w,q,m,s,g)
            for key,v in views.items():
                pair=pd,v.allocation
                crossing=(1<<32)-512
                if v.size<=256:
                    # The 64-byte gain fits the last aligned 256-byte slot.
                    trial({**bases,pair:crossing})
                    crossing=None
                for base in (True,1,1<<36,crossing,bases[pd,1 if v.allocation!=1 else 2]):
                    rejected+=reject(lambda: trial({**bases,pair:base}))
                bad=View(bool(pd),v.allocation,256,v.size)
                rejected+=reject(lambda:trial(v={**views,key:bad}))
            for role,op in (("d46enc" if front else "out4encode",enc),
                            ("qkvz" if front else "out",mac)):
                raw=(build/"a"/(role+".bin")).read_bytes()
                elf=(build/"a"/(role+".elf")).read_bytes()
                payload=raw.ljust((len(raw)+63)&~63,b'\0')
                spec=verify_roles.identify(role,payload,elf)
                kernel=op.kernel
                assert kernel.symbol==spec["entry"]
                assert kernel.pointer_alignment==256
                assert kernel.capabilities==frozenset({"kl1."+spec["engine"]})
                assert op.owner==pd and len(kernel.kinds)==len(op.arguments)
                rejected+=reject(lambda:verify_roles.identify(role,payload[:-1]+bytes([payload[-1]^1]),elf))
                rejected+=reject(lambda:verify_roles.identify(role,payload,elf[:-1]))
                other={"out":"qkvz","qkvz":"out","d46enc":"out4encode","out4encode":"d46enc"}[role]
                rejected+=reject(lambda:verify_roles.identify(other,payload,elf))
                n.expected=role,pd,payload
                for _ in range(2):
                    n.bind(pd,kernel,{"sha256":spec["loader_sha256"],"pc":0},payload,engine=spec["engine"])
                bad=payload[:-1]+bytes([payload[-1]^1])
                rejected+=reject(lambda:n.bind(pd,kernel,{"sha256":sha256(bad).hexdigest(),"pc":0},
                                                bad,engine=spec["engine"]))
    assert len(n.seen)==len(set(n.seen))==8 and rejected==204
    print(json.dumps(dict(unique_registrations=n.seen,rejected=rejected,device_calls=0)))


if __name__=="__main__":
    check(Path(sys.argv[1]))
