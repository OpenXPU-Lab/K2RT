"""Check every supported grouped scan shape before the guarded device screen."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re


def covers(spans, start, stop):
    cursor = start
    for first, length in sorted(spans):
        assert first == cursor and length > 0 and not first % 64 and not length % 64
        cursor = first + length
    assert cursor == stop


def audit_shapes():
    checks = 0
    for k in range(64, 6145, 64):
        reads = [[(base, min(256, k - base)) for base in range(core * 256, k, 16 * 256)]
                 for core in range(16)]
        covers([part for lane in reads for part in lane], 0, k)
        footer = [(core * 64 + 24576, 64) for core in range(16)]
        covers(footer, 24576, 25600)
        chunk = (k + 64 * 64 - 1) // (64 * 64) * 64
        firsts = [(core * 4 + cluster) * chunk for core in range(16) for cluster in range(4)]
        active = [(start, min(k - start, chunk)) for start in firsts if start < k]
        covers(active, 0, k)
        for physical in range(1, 33):
            padded = k * physical
            zero = [(start, min(padded - start, 2048))
                    for worker in range(64) for start in range(k + worker * 2048, padded, 64 * 2048)]
            covers(zero, k, padded)
            checks += 1
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    for arm in ("a", "b"):
        prefix = args.evidence / f"cold-{arm}" / "cluster"
        asm = prefix.with_suffix(".asm").read_text(encoding="utf-8")
        sections = prefix.with_suffix(".sections").read_text(encoding="utf-8")
        assert re.search(r"^0+4 k2rt_matrix_encode_triple_cluster_vec:$", asm, re.M)
        assert re.search(r"\bSHARED_MEMORY\s+00006400\s+00000000\s+BSS", sections)
        assert len(re.findall(r"\s+sync$", asm, re.M)) == 2
        assert all(opcode in asm for opcode in ("l_gm2sm", "l_sm2lm", "s_lm2sm", "mfence", "svadd_s"))
        assert not re.search(r"RELOCATION RECORDS", sections)
        assert 0 < prefix.with_suffix(".bin").stat().st_size <= 8192
    report = dict(geometry_cases=audit_shapes(), shared_bytes_per_cluster=25600, participants=64,
                  shared_copy_producers=4, sync_instructions=2, oracle_scope="host interval proof")
    (args.evidence / "cluster-layout.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
