"""Check the original and candidate identities, CPU contention runs and hot paths."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

SRC = Path(__file__).resolve().parents[2]
PIN = {
    'before/SHA256SUMS':'ebee0a085fafdff5b7b76db3048852ec2c01eb7f43666e90d701e8538c0173e2',
    'host/host.log':'693c5b5cfa972f36737cc9d2c5572a1f2da14815e665209220be2ba51e0c2dbf',
    'v1/candidate/fc/hashes.log':'35fa9f71f0a191d4678c041993b2dc66a23471964fa00bcdb1fbc82b3be69348',
    'v1/candidate/cap/hashes.log':'0b78338f86ca67431180d0b1b0392560fdf2013357a490b703407d7d11d2a344',
    'v1/candidate/fc-build.log':'cb28e398bebe219bce73781bfca76b272e75570c6d66eaad5987b493464c6f62',
    'v1/candidate/cap-cpu.log':'f8affc697409aa43745b04c5cc27929f206230967265bceac06dfb4c72178b44',
    'v1/candidate/fork.log':'94da244e7e10df63802a4a97661356ed883557db89d570ecb120ab0a02bccb7b',
    'v1/candidate/production.sha256':'fda1d5362b143c9eb1943af6440f36b4d159280019d073d5b936e40cf67af961',
    'contest/kit/hashes.log':'82441e1471d5a8506eed974255463ddc18036d1c2d68d833d26b55c2261f0e5d',
    'contest/kit/cpu/contention.csv':'3752713d64d5bfcd571b3d867c01fa928a1ed35850f12ae4728311e12cd04315',
    'contest/kit/cpu/capacity.json':'013691e85f593e88b70413d37f30c340220f24e662c1c0bb23ffedfe54c31b5a',
    'contest/kit/cpu/chunks.jsonl':'d6fa684b2594edb0b8f321cfb2fac134c43a8145728b47549a5dd48661186673',
}


def module(file):
    spec = importlib.util.spec_from_file_location('admission_check', SRC/file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assess(folder):
    base = Path(folder)
    old = base/'before'
    candidate = base/'v1/candidate'
    frozen = base/'v1/source'
    source_manifest = base/'v1/source.sha256'
    require(digest(source_manifest)=='6e87f91c65be244e0bbdc3e523b9ef9cf85d6b78d7bf6bd73888c0a76e38e7d6',
            'tested source manifest')
    for line in source_manifest.read_text().splitlines():
        want, rel = line.split('  ',1)
        require(digest(frozen/rel)==want,'tested source '+rel)
    kit = base/'contest/kit'
    src, binaries = {}, {}
    for relative, expected in PIN.items():
        path = base/relative
        require(digest(path)==expected, relative)
        if not relative.endswith(('hashes.log','production.sha256','host.log','SHA256SUMS')):
            continue
        for sha, name in re.findall(r'^([0-9a-f]{64})  (.+)$',path.read_text(),re.M):
            if relative.startswith('before/'):
                actual = old/name
            elif name.startswith('/tmp/candidate/') or name.startswith('/tmp/kit/'):
                prefix = '/tmp/candidate/' if name.startswith('/tmp/candidate/') else '/tmp/kit/'
                actual = (candidate if prefix=='/tmp/candidate/' else kit)/name[len(prefix):]
                require(binaries.setdefault(actual.name,sha)==sha, name)
            elif name.startswith('/'):
                continue  # external SDK or ephemeral test directory
            else:
                actual = frozen/name
                require(src.setdefault(name,sha)==sha, name)
            require(digest(actual)==sha, name)
    require(len(binaries)==8, 'candidate binaries')
    for path in ('executor/v3/build','capacity/v2'):
        for item in (old/path/'bin').iterdir():
            require(digest(item)==digest(base.parent/path/'bin'/item.name), item.name)
    require(digest(base.parent/'core/libk2rt.so')==binaries['libk2rt.so'], 'Rust core changed')
    for f, start, end in (
            ('backends/logical/card.cpp',b'int perform(',b'int receipt('),
            ('backends/logical/worker.cpp',b'    void put(',b'    int finish('),
            ('tensor/card_reduce/worker.cpp',b'    void run(',b'    bool finish(')):
        def section(root):
            data=(root/f).read_bytes()
            return data[data.index(start):data.index(end,data.index(start))]
        require(section(old)==section(frozen), f+' hot path')
    host = [line for line in (base/'host/host.log').read_text().splitlines() if line.startswith('PASS ')]
    require(len(host)==8 and sum('SIGKILL' in line for line in host)==2, 'host contention')
    require('PASS mock suite' in (candidate/'fc-build.log').read_text() and
            'PASS fork child' in (candidate/'fork.log').read_text() and
            (candidate/'cap-cpu.log').read_text().count('PASS stage controls')==2,'CPU suites')
    cap = module('tensor/card_reduce/verify.py').assess(0,kit/'cpu')
    module('runtime/admission/verify.py').assess(kit/'cpu', cap, simulated=True)
    return dict(candidate=binaries, sources=src, host=host, hot_sections=3,
                simulated_contest=True, device_evidence='separate')


if __name__ == '__main__':
    print(json.dumps(assess(sys.argv[1]),indent=2,sort_keys=True))
