"""Replay the Linux loader observation offline, using only Python's standard library.

From the unpacked archive, verify a real loader capture and its surrounding records:

    python -B -S src/tests/conformance/logical_install/verify_binding.py --frame evidence/device/guard-dab762f2ae86-irelease-maps.json

Omit --frame for just the raw inspect-load.py JSON. Each file describes one process.
This checks symbol resolution during loading. Device work and framework outputs
are verified separately by logical_replay.py.
"""
import os
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = os.environ["K2RT_LOGICAL_RELEASE_ROOT"]
MANIFEST = "c957ac12e41a0cbb268d49954c6b8e403b9e6945c6c4684a62b1671500bc7561"
FINAL_ROOT = ROOT.rsplit("/",1)[0]+"/frelease"
FINAL_MANIFEST = "a9e9474de8eb4cead650c100032f730f921dd0132773271ce711754c7d89fd52"
CARD = {"libk2rt_card.so", "libk2rt-ort-card.so", "k2rt_torch.so"}
# All seven frozen DSOs depend directly or transitively on the buffer API.
RUNTIME = CARD | {"libk2rt.so", "libk2rt_reduce.so", "libk2rt_stage.so", "libk2rt-kl1.so"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON field " + key)
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique)


def verify(path, root=None):
    if root is None:
        root = FINAL_ROOT if Path(path).name.endswith("-frelease-maps.json") else ROOT
    data = read(path)
    require(isinstance(data, dict) and set(data) == {"torch", "mapped", "runtime", "card"},
            "unexpected loader fields")
    require(data["torch"] == "2.11.0+cpu", "unmatched Torch version")
    mapped = data["mapped"]
    require(isinstance(mapped, dict) and set(mapped) == RUNTIME, "incomplete or extra mappings")
    identities = set()
    for name, entry in mapped.items():
        require(isinstance(entry, list) and len(entry) == 3, "invalid mapping for " + name)
        filename, dev, inode = entry
        require(filename == f"{root}/{name}", "unexpected mapped path for " + name)
        require(isinstance(dev, str) and re.fullmatch(r"[0-9a-f]+:[0-9a-f]+", dev)
                and type(inode) is int and inode > 0, "bad file identity for " + name)
        identity = (*[int(part, 16) for part in dev.split(":")], inode)
        require(identity not in identities, "aliased mapped file " + name)
        identities.add(identity)

    def address(key, consumers):
        group = data[key]
        require(isinstance(group, dict) and set(group) == consumers, "unexpected consumers of " + key)
        require(all(type(v) is int and 0 < v < 2**64 for v in group.values()),
                "invalid function pointer for " + key)
        require(len(set(group.values())) == 1, "inconsistent function pointers for " + key)
        return next(iter(group.values()))

    # ASLR can rebase either image independently between processes.
    require(address("runtime", RUNTIME) != address("card", CARD), "distinct APIs share an address")
    return dict(torch=data["torch"], root=str(root), mapped=sorted(mapped),
                runtime_consumers=sorted(data["runtime"]), card_consumers=sorted(data["card"]))


def verify_frame(path):
    path = Path(path)
    result = verify(path)
    root=result["root"]
    manifest=FINAL_MANIFEST if root==FINAL_ROOT else MANIFEST
    frame = read(path.with_name(path.stem + "-frame.json"))
    pre = read(path.with_name(path.stem + "-before.json"))
    post = read(path.with_name(path.stem + "-after.json"))
    require(type(frame["returncode"]) is int and frame["returncode"] == 0
            and frame["stdout"].encode("utf-8") == path.read_bytes(), "loader exit or raw stdout")
    require(frame["argv"][1:] == ["-Bs", root + "/inspect-load.py"]
            and frame["env"]["LD_LIBRARY_PATH"].split(":")[0] == root, "loader invocation")
    require(frame["runtime"] == read(path.parent / "torch-runtime.json")["runtime_files"],
            "changed SDK or Torch files")
    require(len(frame["locks"]) == 2 and frame["locks"] == pre["shared_locks"] == post["shared_locks"]
            and pre["status"] == post["status"] == "ready", "loader locks or host not ready")

    lines = []
    for item in frame["files"]:
        name = item["path"].removeprefix(root + "/")
        require(item["realpath"] == item["path"] == root + "/" + name, "file outside release")
        lines.append(item["sha256"] + "  " + name + "\n")
    require(len(lines) == 25 and sha256("".join(sorted(lines, key=lambda s: s[66:])).encode()).hexdigest()
            == manifest, "unmatched 25-file release")

    samples = (pre, frame["before"], frame["after"], post)
    times = [datetime.fromisoformat(s["time"]) for s in samples]
    require(times == sorted(times), "unordered loader observations")
    require(pre["pci"]["bdf"] == "0000:01:00.0", "unexpected PCI device")
    for sample in samples:
        require(all(sample[k] == pre[k] for k in ("boot_id", "driver_srcversion", "hostname",
                    "kernel", "host_arch", "pci", "services", "p2p_stub")), "host identity changed")
        require(sample["compute_holders"] == [] and set(sample["devices"]) == {"0", "1"},
                "unexpected device or compute holder")
        for pd, device in sample["devices"].items():
            require(device["state"] == "RUNNING" and device["error"] == "no error"
                    and device["resets"] == device["hbm_pages"] == 0 and not device["sessions"],
                    "unhealthy or non-idle PD " + pd)
            issued = device["issued_by_queue"]
            require(len(issued) == 8 and all(type(n) is int and n >= 0 for n in issued)
                    and issued == pre["devices"][pd]["issued_by_queue"], "task activity on PD " + pd)
    require(frame["task_delta"] == {"0": [0] * 8, "1": [0] * 8}, "invalid reported task delta")
    return dict(result, release_sha256=manifest, per_pd_tasks=[0, 0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="raw inspect-load.py JSON")
    parser.add_argument("--frame", action="store_true", help="also verify the frozen release and adjacent snapshots")
    args = parser.parse_args()
    print(json.dumps((verify_frame if args.frame else verify)(args.path), indent=2))
