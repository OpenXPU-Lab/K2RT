# SPDX-License-Identifier: Apache-2.0
"""17-argument ABI for an independently admitted Native17 provider only."""
import ctypes as c
from .native import Arg, GraphCommand, Image, Native, U8


class Image17(c.Structure):
    _fields_ = [*Image._fields_[:-1], ("kinds", U8 * 17)]


class GraphCommand17(c.Structure):
    _fields_ = [*GraphCommand._fields_[:-1], ("args", Arg * 17)]


def _check_layout():
    if (c.sizeof(Arg), c.sizeof(Image17), c.sizeof(GraphCommand17), GraphCommand17.args.offset) != (32, 56, 600, 56):
        raise RuntimeError("incompatible SD17 native layout")


class Native17(Native):
    image_type = Image17
    graph_command_type = GraphCommand17
    arg_slots = 17

    def __init__(self, library):
        _check_layout()
        super().__init__(library, replay=True, sdnn=True, mixed=True)
