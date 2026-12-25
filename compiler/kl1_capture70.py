# SPDX-License-Identifier: Apache-2.0
"""Stack 1.2. An existing bound group can reuse its first projection's lease."""
from dataclasses import dataclass
import struct

from . import kl1_group66 as g
from .portfolio import check


VERSION = 'kl1-stack-capture70-v1'
PREFIX = struct.Struct('<2I')
COUNTERS = struct.Struct('<4Q')
REQUEST_BYTES = g.PROGRAM_BYTES + PREFIX.size
REPORT_BYTES = g.REPORT_BYTES + COUNTERS.size
TABLE_BYTES = 56


@dataclass(frozen=True)
class Capture:
    program: g.Program
    capture_mask: int

    def __post_init__(self):
        check(type(self.program) is g.Program and g._uint(self.capture_mask,4) and
              self.capture_mask & ~self.program.mask == 0,'capture requires an enabled lane')

    def fields(self):
        return dict(bytes=REQUEST_BYTES,capture_mask=self.capture_mask,program=self.program.fields())

    def pack(self):
        return PREFIX.pack(REQUEST_BYTES,self.capture_mask)+self.program.pack()


def make_capture(session, request, cursor, *, mask=0, capture_mask=0, plan=None):
    return Capture(g.make_program(session,request,cursor,mask=mask,plan=plan),capture_mask)


@dataclass(frozen=True)
class Outcome(g.Outcome):
    captured: tuple | None = None
    explicit: tuple | None = None


def _split(data):
    base,counts = g._fields(data,('base','captured'))
    check(type(counts) in (tuple,list) and len(counts)==4 and
          all(g._uint(x,64) for x in counts),'invalid capture counters')
    return base,tuple(counts)


def unpack_report(raw):
    check(type(raw) is bytes and len(raw)==REPORT_BYTES,'capture report size')
    p=g.REPORT.unpack_from(raw)
    base=dict(progress=dict(zip(g.PROGRESS_FIELDS,p[:10],strict=True)),
              lane=[dict(zip(g.LANE_FIELDS,p[k:k+8],strict=True)) for k in range(10,42,8)],
              failed_stage=p[-2],first_group_error=p[-1])
    return dict(base=base,captured=COUNTERS.unpack_from(raw,g.REPORT_BYTES))


def pack_report(data):
    base,counts = _split(data)
    return g.pack_report(base)+COUNTERS.pack(*counts)


def verify_report(request, status, report, after):
    """Never use counters to authorize retries. Publish only after checking the whole stack."""
    check(type(request) is Capture,'expected Stack capture request')
    mask=request.capture_mask
    base,counts=_split(report)
    z=g._verify_report(request.program,status,base,after,mask)
    progress,lanes,stage,_=g._report(base)
    check(sum(l[5] for l in lanes)<=progress[2],'more returned grouped calls than projections')
    for i,(count,lane,arity) in enumerate(zip(counts,lanes,g.ARITY,strict=True)):
        _,_,_,_,prep,submitted,done,failed=lane
        selected=bool(mask & (1<<i))
        check(count==(prep if selected else 0),'missing or unrequested first-projection handoff')
        if not (failed and selected):
            continue
        # At stage 2 the first call can have returned success before we
        # discover a malformed lease. Stage 5 checks release after all calls.
        tail=submitted-arity*done
        if stage<3:
            check(prep==done and tail in ((0,1) if stage==2 else (0,)),
                  'handoff reported before first projection validation')
        elif stage==5:
            check(prep==done+1 and tail==arity,'early group completion')
        else:
            check(prep==done+1 and stage<=arity+1 and stage-2<=tail<=min(stage-1,arity-1),
                  'invalid shared projection failure position')
    if z.disposition!='committed':
        return Outcome(z.disposition,z.status)
    return Outcome(z.disposition,z.status,z.committed_groups,z.ordinary_projections,z.declined_groups,
                   counts,tuple(n-c for n,c in zip(z.committed_groups,counts,strict=True)))
