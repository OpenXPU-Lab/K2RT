# SPDX-License-Identifier: Apache-2.0
"""Bind the ordered GDN executor to one owner-supplied arena per active PD."""
from compiler.v04.residency import Stage, serial_layout
from gdn_txn import LayerBinding


def placement(entries, budgets):
    """entries is an ordered sequence of (layer_id, pd, plan) triples."""
    stages = tuple(Stage(index, pd, **plan.bytes) for index, pd, plan in entries)
    layout = serial_layout(stages, budgets)
    if [s.index for s in stages] != sorted(s.index for s in stages):
        raise ValueError("GDN execution order")
    return layout


def bind(entries, pools, capacities):
    """Use Host boundaries. No scratch view may escape to a later layer."""
    entries = tuple(entries)
    layout = placement(entries, tuple(pools[i].size if i in pools else 0 for i in range(2)))
    mapped = layout.bind(pools, capacities)
    return tuple(LayerBinding(index, plan, pd, mapped[index]) for index, pd, plan in entries)
