#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Derive the admitted W53 host sources from operator-supplied archives."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from import_sources import import_tree
from import_sources import replace_once as one
from provider_manifest import check_images
import w53_source


HERE = Path(__file__).resolve().parent


def stage_images(reviewed, rebuilt, out):
    if reviewed.resolve() == rebuilt.resolve():
        raise ValueError("two distinct W53 build directories required")
    rows = check_images(reviewed, rebuilt)
    folder = out / "images"
    folder.mkdir()
    for row in rows:
        for suffix, expected in row["pins"].items():
            name = f"{row['stem']}.{suffix}"
            data = (reviewed / name).read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError("W53 input changed after review: " + name)
            (folder / name).write_bytes(data)
    (out / "images.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    declarations = ''.join(f'    {{"{r["role"]}","{r["entry"]}",{r["pc"]},{r["extent"]},"{r["extent_sha"]}"}},\n' for r in rows)
    return ('#pragma once\nnamespace sd14 {\nstruct Reviewed {const char *phase,*entry; unsigned pc,extent; const char *extent_sha;};\n'
            'inline constexpr Reviewed metadata[]={\n'+declarations+'};\n}\n')


def put(path,text):
    path.write_bytes(text.encode())


def amend_check(text):
    find='void check(int rc,const char* op){if(rc)throw std::runtime_error(std::string(op)+" rc="+std::to_string(rc));}'
    replace='''#include "sd14_owner.h"
void check(int rc,const char* op){sd14::sdk_failure(op,rc);}
static int sd14_release(void *p){if(p)check(xpu_free(p),"W53 resource release");return 0;}
'''
    return one(text,find,replace)


def amend_headers(unet):
    for file,role in [('resident.h','resident'),('reverse.h','reverse'),('fullpv.h','full'),('crosspv.h','cross'),('geglu.h','geglu')]:
        p=unet/file
        text=p.read_text('ascii').replace('&xpu_free','&sd14_release')
        text=one(text,'        check(xpu_launch_async(fn),', '        '+{
            'resident':'sd14::hold("W53 resident is bind-only in this graph");',
            'reverse':'sd14::hold("W53 reverse QK is bind-only in this graph");',
            'full':'''sd14::require(table==sd14::exp_table && table && zero,"W53 full table or padding owner");
        sd14::span(q,4095*320+40);sd14::span(k,4095*320+40);sd14::span(v,4095*320+40);sd14::span(out,4096*40);
        sd14::dispatch(sd14::Image::full,symbol,fn,4096,4096,40,2,offset/4);''',
            'cross':'''sd14::require(table==sd14::exp_table && table && zero && sd14::dimensions(sd14::Image::cross,rows,77,d,mode,offset/4),
                      "W53 cross table, padding or layout");
        sd14::span(q,size_t(rows)*8*d);sd14::span(k,77u*8*d);sd14::span(v,77u*8*d);sd14::span(out,size_t(rows)*8*d);
        sd14::dispatch(sd14::Image::cross,symbol,fn,rows,77,d,mode,offset/4);''',
            'geglu':'''sd14::require(gelu_table && id==0x1114 && input!=output && sd14::dimensions(sd14::Image::geglu,rows,0,wide,stage,offset/4),
                      "W53 GEGLU table or layout");
        sd14::span(input,size_t(rows)*wide*2);sd14::span(output,size_t(rows)*wide);
        sd14::dispatch(sd14::Image::geglu,symbol,fn,rows,0,wide,stage,offset/4);''',
        }[role]+'\n        check(xpu_launch_async(fn),')
        if role=='resident':
            text=one(text,'        const auto& bytes=admitted.upload;',
                     '        sd14::attest_exp(exp_table);\n        const auto& bytes=admitted.upload;')
        put(p,text)


def assignment(text, key, expression, indent=""):
    result, count = re.subn(r"(?m)^" + indent + key + r"=[^\n]+$",
                            lambda _: indent + key + "=" + expression, text)
    if count != 1:
        raise ValueError("missing or ambiguous W53 path assignment: " + key)
    return result


def portable_paths(unet):
    pipe = unet / "pipeline.py"
    text = one(pipe.read_text("utf-8"), "home=Path.home()\n", "")
    for variable, option in (("checkpoint", "CHECKPOINT"), ("ref", "UNET_REFERENCE"), ("vae_dir", "VAE_REFERENCE")):
        text = assignment(text, variable, f'Path(os.environ["SD14_{option}"])')
    text = one(text, 'vae_dir/"ref"', 'vae_dir')
    text = one(text, 'require(all(prep.get("hash_matches",{}).values()),"input mismatch against reference request")',
               'require(set(prep["hash_matches"]) == set(input_names) and all(prep["hash_matches"].values()),"input mismatch against reference request")')
    put(pipe, text)

    prep = unet / "prepare.py"
    text = one(prep.read_text("utf-8"), "home=Path.home()\n", "")
    text = one(text, "import math\n", "import math\nimport os\n")
    text = assignment(text, "ckpt", 'Path(os.environ["SD14_CHECKPOINT"])')
    text = assignment(text, "ref", 'Path(os.environ["SD14_CLIP_REFERENCE"])', indent="        ")
    put(prep, text)


def prepare(archives, reviewed, rebuilt, out, device_sampler=True):
    out.mkdir(mode=0o700, parents=True)
    policy=stage_images(reviewed, rebuilt, out)
    inputs=out/'import'
    tree=out/'source'
    import_tree(archives,inputs,device_sampler=device_sampler)
    w53_source.generate(inputs,tree)
    unet,vae=(tree/name for name in ('unet','vae'))
    for part in (unet,vae):
        p=part/'unet.cpp'
        text=amend_check(p.read_text('ascii'))
        text=one(text,'~Engine(){xpu_wait();','~Engine(){check(xpu_wait(),"W53 engine completion");')
        text=text.replace('xpu_free(kv.second.','sd14_release(kv.second.')
        if part==unet:
            text=one(text,'#include "resident.h"','#include "sd14_routes.h"\n#include "resident.h"')
        put(p,text)
    for name in ('sd14_owner.h','sd14_routes.h'):
        put(unet/name,(HERE/name).read_text('ascii'))
    put(unet/'sd14_policy.h',policy)
    p=unet/'spatial.h'
    text=one(p.read_text('ascii'),'if(p){xpu_wait();xpu_free(p);}',
             'if(p){check(xpu_wait(),"W53 L3 completion");sd14_release(p);}')
    put(p,text)
    amend_headers(unet)

    p=unet/'trajectory.cpp'
    text=p.read_text('ascii')
    start=text.index('    const HashLibrary image_hash;')
    stop=text.index('    Engine e(',start)
    text=text[:start]+'''    sd14::check_locks();
    const HashLibrary image_hash;
    const auto admitted=sd14::bind(image_hash.sha);
    sd14::device("unet");
'''+text[stop:]
    text=one(text,'    printf("native_softmax_calls',
              '    sd14::plans_complete();\n    printf("native_softmax_calls')
    text=one(text,'scratch.clear();return rc;',
              'scratch.clear();std::printf("SD14_OWNER_EXIT unet\\n");return rc;')
    put(p,text)

    p=vae/'vae.cpp'
    text=one(p.read_text('ascii'),'#include "unet.cpp"','#include "unet.cpp"\n#include "sd14_routes.h"')
    text=one(text,'check(xpu_set_device(0),"card");','sd14::device("vae");')
    text=one(text,'scratch.clear();return 0;',
             'scratch.clear();std::printf("SD14_OWNER_EXIT vae\\n");return 0;')
    put(p,text)

    p=unet/'pipeline.py'
    text=p.read_text('utf-8')
    start=text.index('env["LD_LIBRARY_PATH"]=')
    stop=text.index('input_names=',start)
    text=text[:start]+'''lease_fds=tuple(int(env[f"SD14_LOCK{i}_FD"]) for i in (1,2))
if len(set(lease_fds))!=2 or args.mode!="image" or args.seed!=20261109 or args.negative or args.positive!="a red ceramic mug on a wooden table":
    raise RuntimeError("W53 reviewed fixed request and two hardware leases required")
'''+text[stop:]
    start=text.index('    try:\n',text.index('def reap('))
    stop=text.index('\ndef run():',start)
    text=text[:start]+'    return worker.wait()\n'+text[stop:]
    text=one(text,'env=env,stdin=subprocess.PIPE,stdout=fd,stderr=subprocess.STDOUT)',
              'env=env,stdin=subprocess.PIPE,stdout=fd,stderr=subprocess.STDOUT,pass_fds=lease_fds)')
    text=one(text,'worker.wait(timeout=60)','worker.wait()')
    text=one(text,'env=env,stdout=fd,stderr=subprocess.STDOUT,check=True,timeout=25)',
              'env=env,stdout=fd,stderr=subprocess.STDOUT,check=True,pass_fds=lease_fds)')
    put(p,text)

    portable_paths(unet)

    p=out/'arena_adapter.h'
    text=(HERE/'arena_adapter.h').read_text('ascii')
    text=one(text,'std::abort();','sd14::hold("W53 invalid Rust range retirement");')
    text=one(text,'        if(rc)throw std::runtime_error(std::string("K2RT scratch ")+where+" rc="+std::to_string(rc));',
              '        sd14::sdk_failure(where,rc);')
    text=one(text,'        checked(api.close(&pool),"close");',
              '        sd14::require(!s.failed && !s.live && !s.retired && s.physical_allocs==1 && s.largest_free==capacity,"W53 arena incomplete retirement");\n        checked(api.close(&pool),"close");')
    put(p,text)
    files = [p, *sorted(tree.rglob("*"))]
    pins = [f"{sha256(file.read_bytes()).hexdigest()}  {file.relative_to(out).as_posix()}"
            for file in files if file.is_file()]
    (out / "host-source.sha256").write_bytes(("\n".join(pins)+"\n").encode("ascii"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("reviewed_images", type=Path)
    parser.add_argument("rebuilt_images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host-euler", action="store_true")
    args = parser.parse_args()
    prepare(args.archives, args.reviewed_images, args.rebuilt_images, args.output,
            device_sampler=not args.host_euler)
