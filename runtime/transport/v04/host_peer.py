"""Host-only guarded peer probe tests against the CPU XRE double."""
import json
import os
from pathlib import Path
import subprocess
import sys


def call(tmp, direct, src, size):
    return [str(tmp / "peer-case"), str(direct), str(src), "24", str(size),
            "0", "0x100", "0", "1", "0x100", "0"]


def test(tmp):
    sysfs = tmp / "parameters"
    (sysfs / "kl1_p2p_stub").write_text("0\n")
    for direct in (0, 1):
        (sysfs / "kl1_p2p_direct").write_text(f"{direct}\n")
        for size in (4096, 65536, 1048576, 8388608):
            for src in (0, 1):
                p = subprocess.run(call(tmp, direct, src, size), input="release\n", text=True,
                                   capture_output=True, check=True, timeout=10)
                start, peer, verification, end = map(json.loads, p.stdout.splitlines())
                assert peer["bytes"] == size and peer["source_pd"] == src and start["event"] == "peer_start"
                assert all(verification[k] for k in ("source_all_bytes", "destination_payload", "destination_guards"))
                assert end["status"] == 0 and peer["peer_api_ns"] > 0

    def expect_hold(command, answer, stage, env=None):
        with subprocess.Popen(command, text=True, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
            try:
                p.stdin.write(answer)
                p.stdin.flush()
                while True:
                    record = json.loads(p.stdout.readline())
                    if record["event"] == "hold":
                        assert record["stage"] == stage and p.poll() is None
                        break
            finally:
                p.kill()
                p.wait(timeout=3)

    expect_hold(call(tmp, 1, 0, 4096), "hold\n", "driver_route_unproven")
    expect_hold(call(tmp, 1, 1, 4096), "release\n", "guard_or_payload", dict(os.environ, MOCK_CORRUPT_GUARD="1"))
    (sysfs / "kl1_p2p_stub").write_text("1\n")
    process = subprocess.run(call(tmp, 1, 0, 4096), capture_output=True, text=True, timeout=5)
    assert process.returncode == 2 and json.loads(process.stdout)["event"] == "exit"
    print("K2RT_V04_PEER_CPU_DOUBLE_16_CASES_PLUS_NEGATIVES_PASS")


if __name__ == "__main__":
    test(Path(sys.argv[1]).resolve())
