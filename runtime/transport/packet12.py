# SPDX-License-Identifier: Apache-2.0
"""Coalesce settled physical copy calls without changing a route or completion dependency."""
from dataclasses import dataclass

from .fabric9 import ALIGNMENT, Access, Copy, Route, Step, _candidates


@dataclass(frozen=True)
class Packet:
    """One routed extent, with an explicit dependency decision for its right edge.

    join_next certifies that the next source is already available and that no
    intermediate observer needs this destination before the next copy ends.
    The default preserves the completion boundary.
    """
    copy: Copy
    route: Route
    join_next: bool = False

    def __post_init__(self):
        if not isinstance(self.copy,Copy) or self.route not in ("direct","edma","host") or type(self.join_next) is not bool:
            raise ValueError("routed physical copy and explicit boundary required")


def _compatible(left,right):
    a,b = left.copy,right.copy
    return (left.join_next and left.route == right.route and a.source == b.source and a.destination == b.destination
            and a.source_offset+a.size == b.source_offset and a.destination_offset+a.size == b.destination_offset)


def coalesce(packets, access: Access, *, max_packet_bytes, prefer=None):
    """Return ordered physical packets under a caller-supplied route extent limit.

    The optional predicate receives the exact parts and combined packet. A
    caller can use identity-matched calibration to decline an unprofitable
    merge. Endpoint leases remain the executor's completion authority.
    """
    if type(max_packet_bytes) is not int or max_packet_bytes < 1 or prefer is not None and not callable(prefer):
        raise ValueError("valid packet extent limit and merge predicate required")
    packets = tuple(packets)
    leases = {}
    for packet in packets:
        if not isinstance(packet,Packet):
            raise ValueError("packet route and completion boundary required")
        copy = packet.copy
        for endpoint in (copy.source,copy.destination):
            if (endpoint.identity != access.identity or endpoint.owner != access.owner or
                    leases.setdefault((endpoint.pd,endpoint.lease),endpoint) != endpoint):
                raise ValueError("incompatible physical identity or allocation lease")
        if (packet.route not in _candidates(copy,access) or copy.size > max_packet_bytes or
                packet.route != "host" and (copy.source_offset%ALIGNMENT or copy.destination_offset%ALIGNMENT)):
            raise ValueError("packet route unauthorized or extent outside its physical alignment or limit")
    output = []
    start = 0
    while start < len(packets):
        first = packets[start]
        origin = first.copy
        end = start+1
        while end < len(packets) and _compatible(packets[end-1],packets[end]):
            extent = packets[end].copy.source_offset + packets[end].copy.size - origin.source_offset
            if extent > max_packet_bytes:
                break
            end += 1
        while end > start+1:
            final = packets[end-1]
            extent = final.copy.source_offset+final.copy.size-origin.source_offset
            combined = Copy(origin.source,origin.destination,origin.source_offset,origin.destination_offset,extent)
            packet = Packet(combined,first.route,final.join_next)
            if prefer is None or prefer(packets[start:end],packet) is True:
                break
            end -= 1
        else:
            packet = first
        output.append(packet)
        start = end
    return tuple(output)


def plan_packets(packets, access: Access, *, max_packet_bytes, prefer=None):
    """One completion step per coalesced packet, with no implicit duplex pairing."""
    return tuple(Step(packet.route,(packet.copy,),None) for packet in
                 coalesce(packets,access,max_packet_bytes=max_packet_bytes,prefer=prefer))
