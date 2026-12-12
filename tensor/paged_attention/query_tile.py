"""Create the standalone query-tile kernel from the frozen Q8 arithmetic."""
from argparse import ArgumentParser, FileType
from hashlib import sha256
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ORIGINAL = "e2b78239a4cfb1f190bbac130cfd205274dc89f96727586644eb597104fb51bd"


def source() -> bytes:
    original = (SOURCE / "attention.xpu").read_bytes()
    if sha256(original).hexdigest() != ORIGINAL:
        raise ValueError("original arithmetic identity")
    arithmetic = original[:original.index(b'extern "C" __global__')]
    return arithmetic + (SOURCE / "query_tile.inc").read_bytes() + b"\n#undef PA_INLINE\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=FileType("wb"))
    args = parser.parse_args()
    with args.out:
        args.out.write(source())
