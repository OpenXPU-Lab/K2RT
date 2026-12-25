# SPDX-License-Identifier: Apache-2.0
"""Conditional source counts for --wide's first ALL wave. No launch authority.

Caller has checked the plain plan, the 5287 Common policy and the owner.
One cold PD0, cap 512, active S256, ordinary 0/0, no EVO, no queue variant.
See wide-budget.md. Do not sum results to estimate a multi-wave request.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from compiler.kl1_pool_history import BASE, flash_bytes
from compiler.kl1_q4_split import chunks
from runtime.kl1.stack_profile import ROLES, StackGeometry, require_stack


def first_wave(shape: StackGeometry, *, rows: int, edition: str) -> dict:
    require_stack(shape, edition=edition, capacity=512, max_rows=rows)
    layers = len(shape.widths)
    if rows not in (128, 129) or layers > 64 or len(set(shape.widths)) != 1:
        raise ValueError("expected one homogeneous --wide first wave")
    peak = flash_bytes(shape.dim, 0, rows)
    if peak > BASE:
        raise ValueError("outside the initial shared W8 pool")
    projections = shape.projections(0)
    panels = {r: chunks(k, n, BASE) for r, (k, n) in zip(ROLES, projections)}
    if any(not p or sum(p) != n or max(p) > 4096 or any(x % 16 for x in p)
           for p, (_, n) in zip(panels.values(), projections)):
        raise ValueError("not the plain SDNN combine path")
    count = sum(map(len, panels.values()))
    down = len(panels["down"])
    # Only Flash subdivides this request. Its trailing row already has dense Q.
    last = 1 if rows == 129 else 128
    slices = layers * ((rows+127)//128)
    programs = {
        "quant-perrow-sdnn": 7*layers,
        "v7-dequant-w8": (count-down)*layers,
        "v7-wave102-dequant-w8": down*layers,
        "combine-2pass-sdnn": count*layers,
        "elementwise": 4*layers+1,  # two RMS, two unscaled adds, final RMS
        "elementwise-broadcast": 2*layers+1,
        "attention-rope-phase": 1,
        "attention-rope": 2*layers,
        "flash-set-rows": 2*layers,
        "attention-copy": layers,
        "kv-max-slots58": slices,
        "kv-max-rows58": slices,
        "flash-range": slices,
        "flash-kq-row58": slices,
        "flash-pv-row58": slices,
        "flash-online-ordered": 2*slices,
    }
    # swish + mul are contiguous; one XDNN cast per query slice.
    vendor = dict(fc=count*layers, swish=layers, mul=layers, cast=slices)
    # q4-common.inc::statistics, flash.inc::flash_statistics. Retained HBM
    # capacities accumulate by high-water mark, Flash L3 reports the last tile.
    quant = 2*rows*max(k for k, _ in projections)
    scales = ((8*rows+64+255)//256)*256
    # Q pack, half cast, ranges, peaks, pairs, Flash config, two CL configs.
    flash = (128*shape.hidden*4, 128*shape.hidden*2, 128*shape.heads*32,
             8192, 4*256, 256, 256, 256)
    tmp = 8*rows*max(max(p) for p in panels.values())
    w8 = (quant, scales, tmp, 256, 256, 17408)
    # RoPE phase, phase and rotation configs, shared SET_ROWS descriptor.
    other = (4*rows*shape.dim, 256, 256, 512)
    # Per-allocation rounding of *retained* buffers. Excludes managed arena,
    # weights' out-of-pool scales, code, overlap on resize, SDK and XDNN.
    page = 128 << 10
    buffer_pages = sum((b+page-1)//page for b in w8+flash+other)
    return dict(
        panels=panels, fc_rows=2*rows, programs=programs,
        launches=sum(programs.values()), vendor=vendor, vendor_calls=sum(vendor.values()),
        queue_total=None,
        # Only recurring Common waits at the listed operation boundaries.
        body_waits=(7+6+1+4+6)*layers+slices+2,
        # Q and K configs alternate. The query cast's range and Flash configs
        # are also invalidated on each change from 128 to 1 or back.
        descriptor_waits=2*layers + 2 + (2 if last == 128 else 2*slices),
        workspace=(quant+scales, BASE, sum(flash), flash_bytes(shape.dim, 0, last)),
        buffer_pages=buffer_pages,
        flash_peak_request=peak,
        temporary=tmp,
        scales=layers*sum(4*n for _, n in projections),
        dq_bytes=layers*sum(k*n for k, n in projections),
    )
