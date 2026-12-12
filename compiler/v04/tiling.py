"""Tile a terminal projection over output channels while preserving packed weight rows."""

from dataclasses import dataclass, replace

from .commands import Operation


@dataclass(frozen=True)
class ProjectionTile:
    offset: int
    columns: int
    size: int


def tile_terminal(operations, output, *, max_outputs, group_outputs, block_columns, block_bytes, element_bytes):
    """Return the lowered operations plus physical spans for terminal output materialization.

    Weights must be contiguous over output groups. This applies to row-major block weights
    and panel layouts with the output group as their outermost axis.
    """
    target = operations[-1]
    if not isinstance(target, Operation) or target.arguments[2] != output:
        raise ValueError("expected a terminal projection producing the requested public view")
    weight, x, y, n, k, t = target.arguments
    if not (0 < max_outputs and max_outputs % group_outputs == 0 and n % group_outputs == 0
            and k % block_columns == 0 and n > 0 and k > 0 and t > 0):
        raise ValueError("projection axes do not match the tile and packed block geometry")
    row_bytes = k // block_columns * block_bytes
    if (weight.size, x.size, y.size) != (n * row_bytes, t * k * element_bytes, t * n * element_bytes):
        raise ValueError("projection views do not cover complete, dense weight and activation axes")
    tiled, layout, cursor = [], [], 0
    for begin in range(0, n, max_outputs):
        columns = min(max_outputs, n - begin)
        weight_tile = replace(weight, offset=weight.offset + begin * row_bytes, size=columns * row_bytes)
        size = columns * t * element_bytes
        output_tile = replace(y, offset=y.offset + cursor, size=size)
        tiled.append(replace(target, arguments=(weight_tile, x, output_tile, columns, k, t)))
        layout.append(ProjectionTile(cursor, columns, size))
        cursor += size
    return (*operations[:-1], *tiled), tuple(layout)
