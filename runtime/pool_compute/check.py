"""Run only the isolated CPU mock, including the production adapter and client."""
import os
import json
import struct
import subprocess
import sys
from pathlib import Path
from verify import verify

exe = Path(sys.argv[1]).resolve()
if exe.name != 'mock-fc':
    raise SystemExit('mock executable required')


def run(mode, pd, fault='', profile='small'):
    folder = Path.cwd() / f"{mode}-{pd}-{profile}-{fault or 'ok'}"
    folder.mkdir(exist_ok=True)
    cp = subprocess.run([exe, mode, str(pd), profile], cwd=folder, text=True, capture_output=True,
                        env={**os.environ, 'K2RT_MOCK_FAIL': fault}, timeout=15)
    print(mode, pd, profile, fault, cp.returncode, cp.stdout, cp.stderr, sep=' | ')
    if not fault:
        assert cp.returncode == 0 and 'PASS' in cp.stdout
        verify(folder, mode, pd, profile)
        assert cp.stdout.count('MOCK wait explicit') == {'run': 4, 'single': 1, 'audit': 0}[mode]
        if mode == 'run':
            assert 'resident_hits=9' in cp.stdout and 'reused=18' in cp.stdout
    else:
        assert cp.returncode > 0 and 'PASS' not in cp.stdout
    if fault in ('copy', 'submit', 'wait'):
        assert 'MOCK free' not in cp.stdout and 'MOCK destroy' not in cp.stdout
        assert 'consumed=0' in cp.stderr and 'close=-3' in cp.stderr
    elif fault == 'stream':
        assert 'MOCK free' not in cp.stdout and cp.stdout.count('MOCK destroy') == 1
    else:
        assert cp.stdout.count('MOCK free') == cp.stdout.count('MOCK destroy') == 1


for pd in (0, 1):
    for profile in ('small', 'medium'):
        for mode in ('audit', 'single', 'run'):
            run(mode, pd, profile=profile)
for fault in ('copy', 'stream', 'submit', 'wait', 'guard', 'output', 'weight', 'free'):
    run('run', 1, fault)
print('PASS mock adapter 12 positive, 8 negative')

custom = Path.cwd()/'custom'
custom.mkdir(exist_ok=True)
(custom/'w.bin').write_bytes(bytes([1])*128*128)
(custom/'x.bin').write_bytes(b''.join(bytes([i])*32*128 for i in range(1, 5)))
args = [exe, 'run', '1', 'small', 'w.bin', 'x.bin']
subprocess.run(args, cwd=custom, check=True, timeout=15)
assert (custom/'y.bin').read_bytes() == b''.join(struct.pack('<f', 128*i)*32*128 for i in range(1, 5))
assert json.loads((custom/'receipt.json').read_text())['custom'] == 1
for idx, invalid in enumerate((b'', bytes([128])*4*32*128, bytes(4*32*128+1))):
    bad = custom / f'bad-{idx}'
    bad.mkdir(exist_ok=True)
    (bad/'x.bin').write_bytes(invalid)
    assert subprocess.run([*args[:-2], '../w.bin', 'x.bin'], cwd=bad, timeout=15).returncode == 3
    assert not (bad/'receipt.json').exists()
print('PASS user weights and four distinct inputs, rejected empty, -128 and oversized files')

folder = Path.cwd()/'run-1-small-ok'
receipt = json.loads((folder/'receipt.json').read_text())
changed = json.loads(json.dumps(receipt))
changed['rounds'][2]['h2d_bytes'] += 1
for file, data in [('receipt.json', json.dumps(changed).encode()), ('y.bin', b'forged')]:
    path = folder/file
    original = path.read_bytes()
    try:
        path.write_bytes(data)
        try:
            verify(folder, 'run', 1, 'small')
        except ValueError:
            pass
        else:
            raise AssertionError(file)
    finally:
        path.write_bytes(original)
print('PASS forged output and counters rejected')
