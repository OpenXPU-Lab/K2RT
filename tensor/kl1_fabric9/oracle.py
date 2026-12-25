"""Print independent SHA-256 identities for the final fabric9 payload files."""
from argparse import ArgumentParser
from hashlib import sha256
import json


def payload_sha(count, generation, round_index, channel, source):
    mask = 0xffffffff
    state = (0x314155f3 ^ generation ^ (generation >> 32) ^ count ^
             (0x9e3779b9*(round_index+1)) ^ (0x85ebca6b*(channel+1)) ^ source) & mask
    for _ in range(4096):
        state = (state*1664525 + 1013904223) & mask
    result = sha256()
    for offset in range(0, count, 65536):
        block = bytearray(min(65536, count-offset))
        for i in range(len(block)):
            state = (state*1664525 + 1013904223) & mask
            block[i] = state >> 24
        result.update(block)
    return result.hexdigest()


def identities(flow, count, channels, rounds, generation):
    directions = (0, 1) if flow == "duplex" else (int(flow[0]),)
    if not (flow in ("duplex", "01", "10") and 0 < count <= 32 << 20 and count % 4 == 0 and
            0 < channels <= 4 and 0 < rounds <= 5 and 0 < generation < 1 << 64 and
            count*channels*len(directions) <= 64 << 20):
        raise ValueError("fabric9 shape or generation")
    return {f"s{src}d{1-src}c{channel}/y.bin": payload_sha(count, generation, rounds-1, channel, src)
            for src in directions for channel in range(channels)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("flow", choices=("01", "10", "duplex"))
    for name in ("bytes", "channels", "rounds", "generation"):
        p.add_argument(name, type=int)
    args = p.parse_args()
    print(json.dumps(identities(args.flow, args.bytes, args.channels, args.rounds, args.generation), indent=2))
