#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild the SSE14 source delta from a separately authorized local archive."""

from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


BASE_SHA = "ff283e07737fee602b8e82c214699a0370f2456d758c405cbfda1a6137e49355"
ARCHIVE_SHA = "c38d53278ad3a6354da1a059e574cb211e09a79ff7836c045229efe2f4c01e43"
TAR_SHA = "52731309e5058ea5f8bd1a5af678d4598f6be65d7d16245ad8990723b049d91b"
BASE_PREFIX = "kunlun-driver-p2pd/"
KL1 = "kunlun_module/kunlun/kl1/"
BUILD_VERSION = "0322c392ad80ac403c6936035bf5f57019132c4c / 4.33.0"
GZIP_MTIME = 1797110147


PINS = {
    "xpu_dma.c": (
        "4abe55c353b4c854511c2aef8b2f51553fad674c2e4eeb19108f1ef198ec6d1c",
        "fecf901fba6890056505680f4d11554a9b4aefbdf5a8d1cec61e977b8d2a3730",
    ),
    "xpu_drv.c": (
        "65b602555c5475c9e4509e9a1f9015ce882a6bdbea9622191e6900d1b7af1b54",
        "aa55f94278a17715561182b1997506539e9df6fb62803aba81f504845be9bfb9",
    ),
    "xpu_drv.h": (
        "59d17611dfc93fdaa4834eaa7968939ef3be664413db702b7bc565e59c2d7edf",
        "c7f53abde46a99d13583187025fb70f6f14c573ce28aa56d5a89a31151a9e81e",
    ),
    "xpu_hw.c": (
        "d2516f764000a177d145f4251198ea6121e7ef420ed2590e7d9416ba84f488fd",
        "36840ae453681725a10a8e78676f8e5efc47773441ee419a4fa21874a796549e",
    ),
    "xpu_hw.h": (
        "bbb08807fd2cea580bd19c61b1ffebb076500ae10542679648a806312a9dcc61",
        "85265109a381d68df9944393a640fcc8b4b38e4cfc57d01979b3cf12f9590264",
    ),
    "xpu_ioctl.c": (
        "9afa96d406e075e3d004f835e5eae5d9c6e47b6f79475a4a314ffdc52437ff3a",
        "6bab8dc62dfa419e522232b20369b759d06e2d7575e79b2151075856374e43b8",
    ),
}


def digest(data):
    return sha256(data).hexdigest()


def replace_one(data, previous, current):
    if data.count(previous) != 1:
        raise ValueError("reviewed splice changed")
    return data.replace(previous, current, 1)


def splice(raw, changes):
    cursor, pieces = 0, []
    for first, last, inserted in changes:
        if not cursor <= first <= last <= len(raw):
            raise ValueError("source splice exceeds its checked file")
        pieces.extend((raw[cursor:first], inserted))
        cursor = last
    return b"".join((*pieces, raw[cursor:]))


def edit_wait(raw):
    # Read and reuse the stock declaration, initial observation and deadline
    # from the authenticated input instead of redistributing source context.
    original = raw[25854:25943]
    peer = replace_one(original, b"ssedma_locked", b"ssedma_peer_locked")
    head, last_argument = original.rsplit(b", ", 1)
    helper = b"static " + replace_one(head, b"xpuhw_ssedma_locked", b"ssedma_do_locked")
    helper += b",\n                             " + last_argument[:-2] + b", bool short_poll)\n"
    wrappers = (
        original + b"{\n    return ssedma_do_locked(ssedma, dest, src, sz, cost, false);\n}\n\n"
        + peer + b"{\n    return ssedma_do_locked(ssedma, dest, src, sz, cost, "
        b"READ_ONCE(kl1_p2p_sse_short_poll));\n}\n\n"
    )
    parameters = b'''static bool kl1_p2p_sse_short_poll;
module_param(kl1_p2p_sse_short_poll, bool, 0644);
MODULE_PARM_DESC(kl1_p2p_sse_short_poll, "Short first 250us of KL1 peer SSE wait; default off");

'''
    held = b'''    ktime_t       short_until   = 0;
    ktime_t       spin_until    = 0;

    lockdep_assert_held(&ssedma->lock);
    if (ssedma->completion_unknown)
        return -XPUERR_UNEXPECT;
'''
    timed = replace_one(raw[26815:26839], b"  =", b" =") + b'''    if (short_poll) {
        ktime_t origin = ktime_get();
        spin_until = ktime_add_us(origin, 20);
        short_until = ktime_add_us(origin, 250);
    }
'''
    relax = b'''        if (short_poll && !need_resched() && ktime_before(ktime_get(), spin_until))
            cpu_relax();
        else if (short_poll && ktime_before(ktime_get(), short_until))
            usleep_range(10, 25);
        else
'''
    deadline = replace_one(raw[26899:26969], b"1 * ", b"")
    long_sleep, removals = re.subn(rb" /\*[^*]*\*/", b"", raw[26969:27027])
    if removals != 2:
        raise ValueError("expected two annotations on the stock long sleep")
    sticky = b"        ssedma->completion_unknown = true;\n"
    return splice(raw, (
        (1496, 1496, b"#include <linux/ktime.h>\n#include <linux/moduleparam.h>\n"),
        (25654, 25654, parameters),
        (25854, 25943, helper),
        (26329, 26329, held),
        (26775, 26815, b"    /* Preserve the stock completion counter and overall deadline. */\n"),
        (26815, 26839, timed),
        (26869, 26969, deadline),
        (26969, 27027, relax + b"    " + long_sleep),
        (27111, 27111, sticky),
        (27252, 27252, sticky),
        (27538, 27538, wrappers),
    ))


def edit_ioctl(raw):
    # Keep the driver's logging syntax from the local original. Reword the
    # outcome and return the error before the staging branch can run.
    log = replace_one(raw[39475:39554], b"failed", b"held")
    comma = log.index(b",", log.index(b"0x%llx"))
    newline_literal = log.index(b"\\n", comma)
    log = log[:comma] + log[newline_literal:-1] + b" " + raw[39554:39608].lstrip()
    return splice(raw, ((39475, 39608,
                        b"        /* An error after entering SSE is not evidence that the DMA stopped. */\n"
                        + log + b"        return direct_ret;\n"),))


def rewrite(name, raw):
    before, after = PINS[name]
    if digest(raw) != before:
        raise ValueError("unexpected original source digest: " + name)
    if name == "xpu_hw.c":
        modified = edit_wait(raw)
    elif name == "xpu_ioctl.c":
        modified = edit_ioctl(raw)
    elif name == "xpu_hw.h":
        declaration = replace_one(raw[2987:3072], b"ssedma_locked", b"ssedma_peer_locked")
        modified = splice(raw, ((3072, 3072, declaration),))
    else:
        simple = {
            "xpu_dma.c": (33886, b"peer_"),
            "xpu_drv.c": (9106, b"    xpd->ssedma.completion_unknown = false;\n"),
            "xpu_drv.h": (7464, b"    bool           completion_unknown; "
                          b"/* guarded by lock; cleared only on allocation */\n"),
        }
        pos, delta = simple[name]
        modified = splice(raw, ((pos, pos, delta),))
    if digest(modified) != after:
        raise ValueError("reconstructed source digest mismatch: " + name)
    return modified


def inputs(raw):
    if digest(raw) != BASE_SHA:
        raise ValueError("supply the compatible, separately authorized source archive")
    selected = {}
    with tarfile.open(fileobj=BytesIO(raw)) as archive:
        for entry in archive:
            if entry.isdir() and entry.name == BASE_PREFIX.rstrip("/"):
                continue
            if not entry.name.startswith(BASE_PREFIX):
                raise ValueError("unexpected stock archive prefix")
            name = entry.name[len(BASE_PREFIX):]
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
                    or name != path.as_posix() and not entry.isdir()):
                raise ValueError("unsafe stock archive member")
            if entry.isdir():
                continue
            if not entry.isfile() or name in selected:
                raise ValueError("nonregular or duplicated stock archive member")
            if name == "Makefile" or name.startswith(("kunlun_module/", "include/")):
                selected[name] = entry, archive.extractfile(entry).read()
    return selected


def build(raw):
    sources = inputs(raw)
    core = sorted(n for n in sources if not n.startswith("include/"))
    headers = [n for n in sources if n.startswith("include/")]
    if (len(core), len(headers)) != (304, 48) or not {KL1 + n for n in PINS} <= set(sources):
        raise ValueError("unexpected stock driver and SDK header inventory")
    output = BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in (*core, *headers):
            original, data = sources[name]
            leaf = name.removeprefix(KL1)
            if leaf in PINS:
                data = rewrite(leaf, data)
            entry = copy(original) if name.startswith("include/") else tarfile.TarInfo()
            entry.name = "source/" + name
            entry.mode = original.mode & 0o777
            entry.size = len(data)
            archive.addfile(entry, BytesIO(data))
    unpacked = output.getvalue()
    if digest(unpacked) != TAR_SHA:
        raise ValueError("reconstructed source entries or archive metadata differ")
    compressed = BytesIO()
    with gzip.GzipFile(filename="driver-spin.tar.gz", fileobj=compressed, mode="wb",
                       mtime=GZIP_MTIME, compresslevel=9) as archive:
        archive.write(unpacked)
    result = compressed.getvalue()
    if digest(result) != ARCHIVE_SHA:
        raise ValueError("source tar matches, gzip toolchain differs from the reviewed archive")
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("authorized_archive", type=Path)
    cli.add_argument("--output", type=Path, help="write a fresh private staging archive")
    args = cli.parse_args()
    result = build(args.authorized_archive.read_bytes())
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(result)
    print(json.dumps(dict(authorized_stock_archive_sha256=BASE_SHA, version=BUILD_VERSION,
                          private_candidate_source_sha256=digest(result), source_tar_sha256=TAR_SHA,
                          edited_files=PINS), indent=2))


if __name__ == "__main__":
    main()
