# SPDX-License-Identifier: Apache-2.0
"""Offline counts for one cold ALL request filling a Stack 1.3 KV root.

Same assumptions as wide_budget, including ordinary 0/0 and successful
L3 reservations. The short 512 control supplies a comparison point only.
No launch limits, hardware authorization, prices or measured branch hits.
"""
from compiler.kl1_block61 import Scratch
from compiler.kl1_gqa60 import _tight
from compiler.kl1_kv60 import KVLayout, plan_append
from compiler.kl1_stack62 import ROW_BYTES
from runtime.kl1.stack_profile import require_stack
from .wide_budget import BASE, ROLES, StackGeometry, chunks, first_wave


def _pages(size):
    return (size + 131071) // 131072


def span_budget(shape: StackGeometry, kv: KVLayout, *, model_epoch, finite_values_proof):
    """Use the existing per-request value premise. No synthetic execution receipt."""
    if type(kv) is not KVLayout or kv.writer != "f32-set-rows" or kv.capacity not in (512, 768, 1024):
        raise ValueError("wide F32 writer and whole cold span required")
    cap, m, layers = kv.capacity, kv.max_append, kv.layers
    require_stack(shape, edition=kv.edition, capacity=cap, max_rows=m)
    if (kv.dim, kv.heads, kv.kv_heads, layers) != (
            shape.dim, shape.heads, shape.kv_heads, len(shape.widths)):
        raise ValueError("different KV and projection geometries")
    # Capacity affects the root and mask stride, not the first S256 panel sizes.
    cold = first_wave(shape, rows=m, edition=kv.edition)
    mats = shape.projections(0)
    pool = BASE
    waves = []
    pt = peak = 0
    for pos in range(0, cap, m):
        rows = min(m, cap-pos)
        append = plan_append(kv, pos, _tight(kv.dim, kv.heads, rows, False),
                             _tight(kv.dim, kv.heads, rows, True),
                             scale_bits=kv.scale_bits, model_epoch=model_epoch,
                             finite_values_proof=finite_values_proof, writer=kv.writer)
        plan = append.native.expected_probe()
        parts = append.native.graph.parts
        if plan["q_copies_expected"] != 1 or plan["kv_copies_expected"] or plan["q_cast_calls_expected"] != len(parts):
            raise ValueError("different Flash packing")
        peak = max(peak, *(p.score_bytes for p in parts))
        pool = max(pool, peak)
        # First-layer Q/K/V precede a possible growth. All three still fit
        # one panel. O and FFN follow Flash and use the new high water mark.
        panels = {r: chunks(k,n,pool) for r, (k,n) in zip(ROLES, mats)}
        if any(len(panels[r]) != len(cold["panels"][r]) for r in ROLES):
            raise ValueError("recount W8 expansion and FC")
        pt += layers * sum(n>4096 for panel in panels.values() for n in panel)
        dense, _, flash, _ = cold["workspace"]
        # Ascending spans. The retained pairs buffer grows from 4*256.
        workspace = (dense, pool, flash + parts[0].pairs_bytes - 1024, parts[-1].score_bytes)
        waves.append(dict(pos=pos, rows=rows, keys=append.physical_s, slices=len(parts),
                          key_blocks=plan["key_blocks"], row_kernels=plan["row_kernel_launches_expected"],
                          mask_start=append.mask_offset-kv.mask_offset,
                          mask_last_tile=append.mask_offset-kv.mask_offset+parts[-1].offsets[3],
                          workspace=workspace))

    count = len(waves)
    calls = count * layers
    slices = sum(w["slices"] for w in waves) * layers
    blocks = sum(w["key_blocks"] for w in waves) * layers
    first = waves[0]
    # Reuse the first-wave launch sites, substituting each actual Flash plan.
    explicit = count*(cold["launches"]-first["row_kernels"]*layers) + (4*slices+3*blocks)
    vendor = count*(cold["vendor_calls"]-first["slices"]*layers) + slices
    body = count*(cold["body_waits"]-first["slices"]*layers) + slices
    # Rotate alternates Q/K. Phase and copy change with whole-wave width.
    # Range tracks slice width, Flash tracks both slice width and span.
    tiles = [(min(128,w["rows"]-i), w["keys"]) for w in waves
             for _ in range(layers) for i in range(0,w["rows"],128)]
    def writes(seq):
        return 1 + sum(a!=b for a,b in zip(seq,seq[1:]))
    descriptors = (2*calls + 2*writes([w["rows"] for w in waves])
                   + writes([t[0] for t in tiles]) + writes(tiles))
    scratch = Scratch(m, shape.widths[0])
    private = kv.root_bytes + (2*layers+1)*ROW_BYTES
    work = scratch.root_bytes + 2*scratch.hidden
    packed = layers * sum(k*n//32*18 for k,n in mats)
    reserved = private + work + packed + 2*scratch.hidden + (7*layers+4)*512
    arena = (reserved+4095)//4096*4096
    if arena > 2<<30:
        raise ValueError("outside model arena limit")
    # Round each known allocation independently. Include both old and new
    # FC buffers at growth, both fallback arenas and one retired Flash HBM
    # allocation. SDK, code mapping overhead and allocator policy are opaque.
    tmp = 8*m*max(max(panel) for panel in panels.values())
    programs = tuple(cold["programs"]) + (("combine-2pass-pt-tile",) if pt else ())
    pages = (_pages(arena) + 7*layers + len(programs) + cold["buffer_pages"]
             + _pages(tmp) - _pages(cold["temporary"]))
    extra = _pages(BASE) + 2*_pages(peak) + _pages(tmp)
    return dict(waves=waves, programs=programs, explicit=explicit, vendor=vendor,
                comparison_point=explicit+vendor+2*calls, physical_upper=None,
                body_waits=body, descriptor_waits=descriptors, slices=slices, key_blocks=blocks,
                pt_combines=pt, kv_written=kv.identity_offset, private=private, scratch=work,
                packed=packed, reserved=reserved, arena=arena, arena_pages=_pages(arena),
                retained_pages=pages, provision_pages=pages+extra, flash_peak=peak,
                temporary=tmp, dq_bytes=count*cold["dq_bytes"])
