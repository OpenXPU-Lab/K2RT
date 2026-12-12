"""KL1 Q8_0 tile constraints and materialization of public logits."""

from dataclasses import replace

from compiler.v04.tiling import tile_terminal

from . import archives as a, panel


def raw_projection_spans(kernel):
    decode = kernel.symbol.endswith("gemv_q8") or kernel.symbol.endswith("gemv_q8_full")

    def spans(args):
        n, k, tokens = args
        a.require(0 < n <= 130560 and n % 16 == 0 and 0 < k <= 6144 and k % 1024 == 0
                  and 1 <= tokens <= 28 and (tokens == 1) == decode, "shape outside raw KL1 projection image contract")
        return n * (k // 32) * 34, tokens * k * 4, tokens * n * 4

    return replace(kernel, pointer_spans=spans)


def adapt_registry(registry):
    return tuple(raw_projection_spans(k) if k.signature == panel.RAW else k for k in registry)


def tile_step(step, maximum):
    projection = step.operations[-1]
    a.require(projection.signature in (panel.RAW, panel.PANEL), "terminal logits lack a supported projection layout")
    output = step.io[(projection.owner, "logits")]
    return tile_terminal(step.operations, output, max_outputs=maximum,
                         group_outputs=32 if projection.signature == panel.PANEL else 16,
                         block_columns=32, block_bytes=34, element_bytes=4)


def materialize(blob, layout):
    import numpy as np

    if not layout:
        return np.frombuffer(blob, dtype="<f4").reshape(-1, a.VOCAB)
    tiles = [np.frombuffer(blob, dtype="<f4", offset=tile.offset, count=tile.size // 4).reshape(-1, tile.columns)
             for tile in layout]
    a.require(sum(tile.columns for tile in layout) == a.VOCAB and sum(tile.size for tile in layout) == len(blob),
              "tiled readback does not cover the full vocabulary")
    if len(tiles) == 1 or tiles[0].shape[0] == 1:
        return np.frombuffer(blob, dtype="<f4").reshape(-1, a.VOCAB)
    return np.concatenate(tiles, axis=1)
