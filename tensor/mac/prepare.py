"""Generate a private build header only from the locked SDNN MAC image."""
from pathlib import Path
from hashlib import sha256
import sys

folder, target = map(Path,sys.argv[1:])
stem = folder / "cdnn_mac_int16_pipe2"
code = stem.with_suffix(".bin").read_bytes()
entry = stem.with_suffix(".entry").read_bytes()
if len(code) != 4056 or sha256(code).hexdigest() != "39bbdbf87e48e8bda1f5713de1795d7078763209a1f1712759b85392f87eb63d":
    raise ValueError("unexpected int16 MAC image")
if entry != b"_Z20cdnn_mac_int16_pipe2PfPKsS1_iiiiiii\n":
    raise ValueError("unexpected kernel entry")
target.write_text('static const char mac_entry[]="' + entry.strip().decode('ascii') +
                  '";\nstatic const uint8_t mac_image[4096]={' +
                  ','.join(map(str,code)) + '};\n', encoding="ascii")
print("MAC logical_bytes=4056 physical_bytes=4096 padded_sha256=" +
      sha256(code.ljust(4096,bytes(1))).hexdigest())
