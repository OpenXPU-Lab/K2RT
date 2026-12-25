# SPDX-License-Identifier: Apache-2.0
"""Offline Native96 compiler inputs. No catalog discovery or owner authority."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys

from compiler import (dispatch, kl1_iq, kl1_iq_group, kl1_iq_lease, kl1_iq_program,
                      kl1_resident, kl1_top8, portfolio, registry)
from compiler import (kl1_iq_blocks, kl1_iq_callback, kl1_iq_evidence, kl1_iq_owner,
                      kl1_iq_preflight, kl1_iq_verify)
from compiler.ir import regions, schedule
from compiler.portfolio import Limits, check, digest, pin
from compiler.v04 import commands
from . import formats, iq_chain


def fingerprint():
    """Inventory for comparison with an independently approved checkout at startup."""
    modules = (sys.modules[__name__], formats, iq_chain, kl1_iq, kl1_iq_group, kl1_iq_lease, kl1_iq_program,
               kl1_resident, kl1_top8, dispatch, portfolio, registry, regions, schedule,
               kl1_iq_blocks, kl1_iq_callback, kl1_iq_evidence, kl1_iq_owner,
               kl1_iq_preflight, kl1_iq_verify, commands, sys.modules[commands.Launch.__module__])
    return digest(('iq-native96-sources-v1', {
        m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }))


@dataclass(frozen=True)
class Bindings:
    """Bind the original compiler to independently approved sources."""
    source: str
    schedule53 = regions

    def __post_init__(self):
        check(pin(self.source) and self.source == fingerprint(), 'Native96 sources')
        check(regions.Access is schedule.Access, 'schedule identity')

    def inputs(self, **kwargs):
        """Supply the same arguments to compile_block and callback preflight."""
        check('search' not in kwargs and 'shape' not in kwargs, 'ambiguous compiler inputs')
        return dict(kwargs, search=self, shape=shape)


def workload(comparison):
    """Derive component limits only after parent verification of the comparison."""
    check(type(comparison) is kl1_iq.Comparison, 'component comparison')
    comparison.offers()
    s = comparison.study
    limits = Limits(comparison.hardware, frozenset(('pd0', s.artifact)),
                    frozenset((s.region.contract,)), (comparison.reserved, 0))
    return kl1_resident.Workload(s.region.model, s.structure, s.artifact,
                                 limits, comparison.pd, comparison.reserved)


def shape(formats, rows, active, wide):
    """The independent Native96 capacity check for one registered callback block."""
    formats = tuple(formats)
    check(formats in (('IQ2_S', 'IQ2_S'), ('IQ2_S', 'IQ3_XXS'), ('IQ3_XXS', 'IQ3_XXS')),
          'Native96 formats')
    # Each natural M4 consumes four slots of the same expert in distinct rows.
    check(all(type(z) is int for z in (rows, active, wide)) and 4 <= rows <= 32 and
          8 <= active <= min(256, rows*8-3*wide) and 1 <= wide <= 8*(rows//4),
          'Native96 groups')
    sizes = [8192*rows, 256*rows, 16384*rows, 8192*rows]
    for fmt, k, n, batch in zip(formats, (2048, 512), (1024, 2048), (rows, 8*rows), strict=True):
        iq2 = fmt == 'IQ2_S'
        sizes.extend((active*k*n//256*(82 if iq2 else 98), 8256 if iq2 else 1216,
                      batch*k*32, 256*batch, 256*batch, k*n, 8*rows*k*n//4, 8*rows*n*4))
    arena = sum((n+767)//256*256 for n in sizes)
    check(arena <= 109051904-3528448, 'Native96 arena')
    code = 5760+2560+3328+3072+sum(11200 if f == 'IQ2_S' else 11008 for f in set(formats))
    fixed = 27*rows+2*active
    scalar = rows*8-wide*4
    return dict(calls=[fixed+16*rows, fixed+2*(scalar+wide)], scalar=scalar,
                data=sum(n+512 for n in sizes), arena=arena, code=code,
                bindings=4+2*len(set(formats)),
                written=sum(n+512 for i, n in enumerate(sizes) if i not in (0, 1, 4, 5, 12, 13)))
