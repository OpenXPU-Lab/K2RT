# SPDX-License-Identifier: Apache-2.0
"""Create an opt-in GDN30 build tree. No change to the source checkout."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent
G = NATIVE/'gdn'
R4 = NATIVE.parent/'operators/w13_radix4'
sys.path[:0] = [str(HERE), str(R4)]
import generate
from verify_roles import identify, roles

REPLACE = {'r4front':'qkvz', 'r4back':'out'}
REUSE = {'d46enc':'d46enc', 'encode':'out4encode'}
PLAN = {
    'gdn46_data.inc':'c74eb7210e151689bf93acb26ca012f97232ad374a769febd915f6823b60e5b7',
    'gdn_weights.inc':'760a48aedf9645dc65f70a3c778a3d15a506484ab7b2282ed4050e01a78a9bb7',
    'images.json':'38c1e7c4c2d9db2613aefd1dd723cd0b7fc14f8e1bd9f9f4c9f238ea086092f9',
}
WEIGHTS = 'fbd9024c560e2c6715d0dc9646cc404797c521857d6a8e28431ac1dd13281c58'


def require(ok, label):
    if not ok:
        raise ValueError(label)


def checked(path, pin):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest()==pin, str(path))
    return data


def check_planes(root):
    desc = json.loads(checked(root/'manifest.json', WEIGHTS))
    count = size = 0
    for item in desc['layers']:
        for name, field in item['planes'].items():
            f = root/('l%02d'%item['layer'])/(name+'.bin')
            require(f.is_file() and not f.is_symlink() and f.stat().st_size==field['bytes'], str(f))
            checked(f, field['sha256'])
            count += 1
            size += field['bytes']
    require((count,size)==(60,554958848), 'sparse normal10 inventory')


def replacement_tables(out):
    generate.convert(G, out, R4)
    files = {name:checked(out/name,pin) for name,pin in PLAN.items()}
    # Keep the B manifest and every unmodified weight keyed to the original tree.
    suffixes = rb'(r4fw|r4bw|r4fm_normal10|r4bm_normal10)'
    data, changed = re.subn(rb'gdn/weights/(l\d\d/)'+suffixes+rb'\.bin"', rb'gdn/normal10/\1\2.bin"', files['gdn_weights.inc'])
    require(changed==60 and data.count(b'gdn/weights/')==194, 'normal10 plane mapping')
    files['gdn_weights.inc'] = data
    return files


def header(data):
    require(data.count(b'image_count=18,')==1, 'base image count')
    return data.replace(b'image_count=18,',b'image_count=17,')


def mapped_images(manifest, existing, build):
    specs = roles()
    result = {}
    require(len(manifest['images'])==17, 'image count')
    for row in manifest['images']:
        key = row['role']
        if key in REPLACE or key in REUSE:
            role = (REPLACE | REUSE)[key]
            spec = specs[role]
            for side in ('a','b'):
                stem = build/side/role
                raw = stem.with_suffix('.bin').read_bytes()
                require(len(raw)==spec['image_bytes'], 'extent '+key)
                data = raw.ljust(spec['loader_bytes'],bytes(1))
                identify(role, data, stem.with_suffix('.elf').read_bytes())
            if key in REUSE:
                require(existing(key)==data, 'shared encoder '+key)
        else:
            data = existing(key)
        n = row['raw_bytes']
        require(key not in result and row['pc']==0 and len(data)==row['loader_bytes'] and not any(data[n:])
                and hashlib.sha256(data).hexdigest()==row['loader_sha256']
                and hashlib.sha256(data[:n]).hexdigest()==row['raw_sha256'], 'image '+key)
        result[key] = data
    require(len({row['symbol'] for row in manifest['images']})==17, 'duplicate symbol')
    return result


def prepare(images, build, sparse, out):
    if not __debug__:
        raise ValueError('assertions required')
    require(not out.exists() and not out.is_symlink() and not out.resolve().is_relative_to(NATIVE), 'new output outside native')
    check_planes(sparse)
    checked(NATIVE/'gdn_stage.py','87b91f4d82068ad0662fc8c8e0eceeb1f9a801827124fc3a5dcfbf8b00328391')
    checked(NATIVE/'build_joint.sh','47e947f0040be63c0887a22142ebdd20d0591c1029a990594ec8f7a493efb28e')
    out.mkdir()
    tables = replacement_tables(out/'tables')
    manifest = json.loads(tables['images.json'])
    material = mapped_images(manifest, lambda key:(images/(key+'.bin')).read_bytes(), build)
    dst = out/'native'
    shutil.copytree(NATIVE,dst,ignore=shutil.ignore_patterns('__pycache__'))
    (out/'images').mkdir()
    for role,data in material.items():
        (out/'images'/(role+'.bin')).write_bytes(data)
    for name,data in tables.items():
        (dst/'gdn'/name).write_bytes(data)
    (dst/'gdn/gdn46_plan.h').write_bytes(header(checked(G/'gdn46_plan.h',
        '56e9b3ec8bc6b50eb0056d63c1198a474a84252a0b80039c0ce6adff893a5821')))
    (out/'graph').mkdir()
    shutil.copyfile(NATIVE.parent/'graph/capture_test.cpp',out/'graph/capture_test.cpp')
    shutil.copyfile(NATIVE.parent/'graph/gdn_capture.h',out/'graph/gdn_capture.h')
    # The copy of gdn_stage.py still checks B's manifest. The second read-only
    # tree has its own manifest and owner-side per-plane digest verification.
    stage = dst/'gdn_stage.py'
    code = stage.read_text()
    marker = '(out/"assets/gdn/weights").symlink_to(weights.resolve(),target_is_directory=True)'
    require(code.count(marker)==1,'stage weights anchor')
    extra = '\n    (out/"assets/gdn/normal10").symlink_to(Path('+repr(str(sparse.resolve()))+'),target_is_directory=True)'
    stage.write_text(code.replace(marker,marker+extra))
    (out/'READY').write_text(WEIGHTS+'\n')


if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('usage: prepare.py B_IMAGES R4_BUILD SPARSE NEW_DIR')
    prepare(*(Path(s) for s in sys.argv[1:]))
