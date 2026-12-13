# SPDX-License-Identifier: Apache-2.0
"""Reviewed KL1 adapters for the paired K32 projection program."""

from hashlib import sha256


IMAGES = {
    "compact": ("k2rt_block8", "sdnn", "6198f352385922764f54504f459a25755d110142642f0078732e75676d7e672d"),
    "rows": ("k2rt_rows12", "cl", "a78a17dc38730884a35a56692f534e1357e2cecae30c68cc1eb8dcaffda11b16"),
    "residual_pack": ("k2rt_residual15_pack", "cl", "065d851a040bc7b9462aa60c5586cb1644d36c3fee6298672a966fc489465ec6"),
    "residual_merge": ("k2rt_residual15_merge", "cl", "a23d02508fb3a476c85fd77d856f1fa8156970f7360d26cad7bb90dfbce20bdb"),
}


def catalog(directory):
    images = {}
    for name, (symbol, _, expected) in IMAGES.items():
        payload = (directory / (name + ".bin")).read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError("unexpected paired projection kernel " + name)
        images[symbol] = dict(pc=0, sha256=expected, payload_bytes=len(payload)), payload
    return images
