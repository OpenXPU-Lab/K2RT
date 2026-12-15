"""Synthetic plan metadata. No weights or model bytes are generated."""

import json
import sys


def fixture():
    bank_size = 115343360
    shapes = ([2048, 512, 256], [2048, 512, 256], [512, 2048, 256])
    return {
        "schema": "k2rt.main41.plan.v1",
        "model": {"bytes": 3 * bank_size + 256, "sha256": "1" * 64},
        "devices": [{"pd": pd, "ordinal": pd, "pci": 0, "model": 0} for pd in range(2)],
        "pools": [
            {"index": 2, "pd": 0, "bytes": 3 * bank_size},
            {"index": 0, "pd": 0, "bytes": 32 * 1024 * 1024},
            {"index": 1, "pd": 1, "bytes": 32 * 1024 * 1024},
        ],
        "workspaces": [0, 1],
        "layers": [{"id": 0, "pd": 0, "id13": {"gu0": "5" * 64, "gu1": "6" * 64, "down": "7" * 64},
                    **{bank: {"at": 256 + i * bank_size, "bytes": bank_size, "pool": 2,
                              "offset": i * bank_size, "format": "IQ3_S", "shape": shapes[i],
                              "sha256": str(2 + i) * 64} for i, bank in enumerate(("gate", "up", "down"))}}],
        "other": [],
    }


if __name__ == "__main__":
    plan = fixture()
    devices = plan.pop("devices")
    if sys.argv[1:] == ["model"]:
        output = plan
    elif sys.argv[1:] == ["devices"]:
        output = {"schema": "k2rt.main41.devices.v1", "devices": devices}
    else:
        raise SystemExit("usage: python3 manifest.py model|devices")
    sys.stdout.write(json.dumps(output, indent=2) + "\n")
