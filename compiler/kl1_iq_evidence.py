# SPDX-License-Identifier: Apache-2.0
"""Borrowed IQ verification evidence. Never issues or consumes a permission."""
from dataclasses import dataclass
from hashlib import sha256
from struct import pack
from . import kl1_iq_preflight as pre
from .portfolio import check, digest, pin


@dataclass(frozen=True)
class Source:
    length: int
    spans: tuple     # gate, up, down: first byte in file and bytes per expert
    gold: tuple      # body digests in original 20-region order
    installed: str   # initial guarded arena, independently pinned on installation


@dataclass(frozen=True)
class Evidence:
    application: str  # request identity, from the original parent
    session: str      # unique process/open lifetime, from Installed
    subject: str      # commitment to the complete MAIN62 result
    key: str          # comparison only, never a permission


def _u(n):
    check(type(n) is int and 0<=n<2**64,'integer field')
    return pack('<Q',n)


def _hex(s):
    check(pin(s),'commitment')
    return s.encode('ascii')


def propose(a, decision, state, source, application):
    """Recompute from independently verified installation and immutable input.
    A caller must not supply its own installation or choose its own application.
    """
    pair=_project(a,decision,state,source,application)
    return None if pair is None else pair[0]


def _project(a,decision,state,source,application):
    """Keep the exact original owner projection alongside its commitment."""
    r=pre.match(a,decision,state)
    if r is None:
        return None
    check(type(source) is Source and type(source.spans) is tuple and len(source.spans)==3
          and type(source.gold) is tuple and len(source.gold)==20 and
          source.gold[3]==a['oracle'],'source')
    f=r['fields']
    subject=digest(r)
    h=sha256(b'K2RT-IQ63-B-v1')
    add=h.update
    for v in (application,state.session,subject):
        add(_hex(v))
    for n in f:
        add(_u(n))
    add(_u(r['stream'][0]))
    add(_hex(r['stream'][1]))
    add(_hex(a['model']))
    add(_hex(sha256(a['ids']+a['coeff']+a['x']).hexdigest()))
    add(_u(source.length))
    spans=[]
    for spec,fmt in zip(source.spans,(f[3],f[3],f[4]),strict=True):
        check(type(spec) is tuple and len(spec)==2,'span')
        start,size=spec
        add(_u(start))
        add(_u(size))
        end=start+size*f[2]
        check(fmt in (18,22) and size==(82 if fmt==22 else 98)*4096 and
              0<start<=end<=source.length and
              all(end<=x or y<=start for x,y in spans),'tensor coverage')
        spans.append((start,end))
    add(_u(len(state.bank)))
    for expert in state.bank:
        add(_u(expert))
        for item in a['slices'][expert]:
            add(_hex(item))
    for gold in source.gold:
        add(_hex(gold))
    add(_hex(source.installed))
    for i,role in enumerate(pre.program.ROLES):
        if role not in a['desc']:
            continue
        im=a['desc'][role]
        name=im['symbol'].encode('ascii')
        check(name and b'\0' not in name,'symbol')
        add(_u(i))
        add(_u(len(name)))
        add(name)
        add(_u(im['loader_bytes']))
        add(_hex(im['loader_sha256']))
    return Evidence(application,state.session,subject,h.hexdigest()),r


def compare(candidate, approved):
    """Full equality against the trusted parent's prior record before atomic claim."""
    if candidate is None or approved is None:
        return None
    check(type(candidate) is Evidence and type(approved) is Evidence and candidate==approved
          and all(pin(v) for v in (candidate.application,candidate.session,candidate.subject,
                                   candidate.key)),'scope or evidence conflict')
    return candidate.key
