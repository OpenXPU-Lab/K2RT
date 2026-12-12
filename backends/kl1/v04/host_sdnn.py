"""Test optional SDNN registration and graph replay with the CPU XRE double."""

import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from struct import pack
import sys

from compiler.v04.commands import BUFFER, U32 as SCALAR, Kernel, Launch, Signature, View, Wait
from examples.kl1_v04.native import Image, Native, NativeError, U8, U64, counter_delta


GRANTS = [dict(pd=pd, ordinal=pd, generation=101 + pd, pci=0x100, model=0) for pd in (0, 1)]
KINDS = (BUFFER, BUFFER, SCALAR)
KERNEL = Kernel(Signature("test-add", (), ()), "sd_word", KINDS, 4, 1, frozenset(), lambda _: (4, 4))
CODE = b"sd!!"
PIN = sha256(CODE).hexdigest()


def reject(call, number):
    try:
        call()
    except NativeError as error:
        assert error.code == number, error
    else:
        raise AssertionError("expected rejected request")


library, mode = Path(sys.argv[1]), sys.argv[2]
os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
os.environ["K2RT_V04_ENABLE_SDNN"] = "0" if mode == "disabled" else "1"
native = Native(library, replay=True, sdnn=True)
native.open(GRANTS)

if mode == "disabled":
    before = native.report()
    reject(lambda: native.bind(0, KERNEL, dict(pc=0, sha256=PIN), CODE, engine="sdnn"), -9)
    assert native.report() == before
    assert native.close() == 0
    print("SD bind rejected in the default CL process")
    sys.exit(0)

before = native.report()
image = Image(b"sd_word", PIN.encode(), 0, 4, 1, len(KINDS), (U8 * 16)(*KINDS))
reject(lambda: native.call("bind", native.session, 0, c.byref(image), c.c_char_p(CODE), len(CODE), c.byref(U64())), -9)
assert native.report() == before

commands = []
for pd in (0, 1):
    x, intermediate, y = (View(pd, 0, 64*slot, 4) for slot in range(3))
    native.allocate(pd, 0, 256)
    native.upload(x, pack("<I", 400 + pd))
    native.bind(pd, KERNEL, dict(pc=0, sha256=PIN), CODE, engine="sdnn")
    commands.extend((Launch(pd, KERNEL, (x, intermediate, 15)), Launch(pd, KERNEL, (intermediate, y, 22)), Wait(pd)))
before = native.report()
native.prevalidate(commands)
assert native.report() == before and native.execution_calls == 0
native.execute(commands)
count = counter_delta(before, native.report())
assert native.execution_calls == 1 and count["launches"] == count["launch_attempts"] == 4 and count["waits"] == 2
assert [native.download(View(pd, 0, 128, 4)) for pd in (0, 1)] == [pack("<I", 437), pack("<I", 438)]
assert native.close() == 0 and not native.session
os.environ["K2RT_V04_ENABLE_SDNN"] = "0"
reject(lambda: native.open(GRANTS), -4)
assert not native.session
print("SD SDK registration, two-PD graph dependencies, tail waits and process engine isolation passed")
