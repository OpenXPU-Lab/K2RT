"""Schedule the halves of a host-staged bridge on their respective owners."""

from dataclasses import dataclass

from .commands import Copy, Launch, View, Wait


COPY_CHUNK = 1024 * 1024
ORDINARY, COPY_READ, COPY_WRITE = 0, 5, 6


@dataclass(frozen=True)
class OverlapSchedule:
    operations: tuple[tuple[int, int], ...]
    counts: dict[str, int]


def _validate(commands):
    pending = set()
    for command in commands:
        if isinstance(command, Launch):
            if command.owner not in (0, 1) or any(isinstance(arg, View) and arg.owner != command.owner
                                                for arg in command.arguments):
                raise ValueError("bridge overlap requires domain-local launches")
            pending.add(command.owner)
        elif isinstance(command, Wait):
            if command.owner not in pending:
                raise ValueError("bridge overlap requires waits for active domains")
            pending.remove(command.owner)
        elif isinstance(command, Copy):
            source, destination = command.source, command.destination
            if (pending or {source.owner, destination.owner} != {0, 1}
                    or source.size != destination.size or source.size < 1):
                raise ValueError("invalid host-staged bridge")
        else:
            raise TypeError(f"unknown lowered command {command}")
    if pending:
        raise ValueError("bridge overlap requires a complete tail wait")


def overlap_schedule(commands):
    """Keep the original submissions and transfer spans on each owner.

    On the outbound bridge, drain the source and download before draining
    the destination. On the inbound bridge, issue each local prefix only
    after its source bytes have reached host staging. The other owner can
    then upload and issue its commands. Each transfer half still requires
    idle state and the original Rust transfer checks on its own owner.
    """
    commands = tuple(commands)
    _validate(commands)
    result = []
    counts = dict(early_primary_copies=0, early_primary_launches=0, early_primary_matrix_commands=0,
                  late_destination_waits=0, overlap_copy_bytes=0)
    index = 0
    while index < len(commands):
        command = commands[index]
        if not isinstance(command, Copy) or command.source.size > COPY_CHUNK:
            result.append((index, ORDINARY))
            index += 1
            continue
        owner = command.source.owner
        if index >= 2 and all(isinstance(cmd, Wait) for cmd in commands[index - 2:index]):
            # The two adjacent waits must be the final joins for this copy.
            source_wait, destination_wait = index - 2, index - 1
            if commands[source_wait].owner != owner:
                source_wait, destination_wait = destination_wait, source_wait
            result[-2:] = [(source_wait, ORDINARY), (index, COPY_READ),
                           (destination_wait, ORDINARY), (index, COPY_WRITE)]
            counts["late_destination_waits"] += 1
            index += 1
        else:
            end = index + 1
            matrix = 0
            while end < len(commands):
                node = commands[end]
                if not isinstance(node, Launch) or node.owner != owner:
                    break
                matrix += node.kernel.symbol == "xdnn_i8_products"
                end += 1
            # The host transfer competes with additional SDK submissions.
            # Move work only when there is a local matrix before the peer.
            if (not matrix or end == len(commands) or not isinstance(commands[end], Launch)
                    or commands[end].owner != command.destination.owner):
                result.append((index, ORDINARY))
                index += 1
                continue
            result.append((index, COPY_READ))
            result.extend((i, ORDINARY) for i in range(index + 1, end))
            result.append((index, COPY_WRITE))
            counts["early_primary_copies"] += 1
            counts["early_primary_launches"] += end - index - 1
            counts["early_primary_matrix_commands"] += matrix
            index = end
        counts["overlap_copy_bytes"] += command.source.size
    return OverlapSchedule(tuple(result), counts)
