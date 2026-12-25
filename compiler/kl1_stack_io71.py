# SPDX-License-Identifier: Apache-2.0
"""Pack a synchronous CPU boundary for an existing Stack session on a 64-bit host.

The address space, access rights, lifetime and memory pinning if required are
the caller's responsibility. Process-local pointers are never proof of identity.
"""
from dataclasses import dataclass
import struct

from . import kl1_group66 as g, kl1_capture70 as h
from .portfolio import check

VERSION='kl1-stack-io71-v1'
HEADER=struct.Struct('<2I')
POINTERS=struct.Struct('<4Q')
COUNTERS=struct.Struct('<2Q4I')
REQUEST_BYTES=HEADER.size+h.REQUEST_BYTES+POINTERS.size
REPORT_BYTES=h.REPORT_BYTES+COUNTERS.size
TABLE_BYTES=64
FIELDS=('uploaded_bytes','downloaded_bytes','upload_attempted','download_attempted','delivered','reserved')
ROW=2048*4


def _span(address,n):
    return (g._uint(address,64) and not address%4 and
            (0<address and address+n<1<<64 if n else not address))


@dataclass(frozen=True)
class Buffers:
    execution: h.Capture
    source: int
    destination: int

    def __post_init__(self):
        check(type(self.execution) is h.Capture,'Stack 1.2 binding required')
        check(_span(self.source,self.input_bytes) and _span(self.destination,self.output_bytes),
              'unaligned, wrapped, missing or unexpected host array')
        check(not self.output_bytes or self.source+self.input_bytes<=self.destination or
              self.destination+self.output_bytes<=self.source,'overlapping host arrays')

    @property
    def input_bytes(self):
        return self.execution.program.request.rows*ROW

    @property
    def output_bytes(self):
        return self.execution.program.request.output_rows*ROW

    def pack(self):
        return (HEADER.pack(REQUEST_BYTES,0)+self.execution.pack()+
                POINTERS.pack(self.source,self.input_bytes,self.destination,self.output_bytes))


def _split(report):
    inner,*counts=g._fields(report,('execution',*FIELDS))
    check(all(g._uint(v,64) for v in counts[:2]) and all(g._uint(v,1) for v in counts[2:]) and
          not counts[-1],'bad I/O report counters or flags')
    return inner,counts


def unpack_report(raw):
    check(type(raw) is bytes and len(raw)==REPORT_BYTES,'malformed I/O report')
    return dict(execution=h.unpack_report(raw[:h.REPORT_BYTES]),
                **dict(zip(FIELDS,COUNTERS.unpack_from(raw,h.REPORT_BYTES),strict=True)))


def pack_report(report):
    inner,counts=_split(report)
    return h.pack_report(inner)+COUNTERS.pack(*counts)


@dataclass(frozen=True)
class Delivery:
    disposition: str
    status: int
    committed: bool
    delivered: bool
    result: h.Outcome | None


def verify_report(request,status,report,after):
    """Do not publish, retry or back up the caller's cursor on any error."""
    check(type(request) is Buffers and type(status) is int and -10<=status<=0,'bad I/O call')
    inner,(sent,read,up,down,done,_)=_split(report)
    cap=request.execution
    # A successful model commit can outlive a failing download. Check the
    # complete inner report even then, and never make its output available.
    failed_read=bool(status and down)
    result=h.verify_report(cap,0 if failed_read else status,inner,after)
    committed=result.disposition=='committed'
    size=request.output_bytes
    if status==0:
        check(committed and done and up and sent==request.input_bytes and down==bool(size) and read==size,
              'missing synchronous delivery')
        return Delivery('delivered',0,True,True,result)
    check(not done,'output published on error')
    if failed_read:
        check(committed and up and size and sent==request.input_bytes and status in (-5,-6,-8) and
              (read==0 or read==size and status==-5),'invalid post-commit failure')
        return Delivery('committed-undelivered',status,True,False,None)
    check(not committed and not read and sent in (0,request.input_bytes),'unexpected transfer progress')
    if result.disposition=='started-failed':
        check(up and sent==request.input_bytes,'execution without input')
        return Delivery('started-failed',status,False,False,None)
    check(result.disposition=='preflight-rejected' and (up or not sent),'unbound upload count')
    return Delivery('upload-failed' if up else 'preflight-rejected',status,False,False,None)
