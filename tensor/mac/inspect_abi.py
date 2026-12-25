"""Check the pinned Linux x86-64 SDNN host ABI without loading the SDK."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from transfer import blocks, ensure, digest

# Disassembly checks use GNU objdump Intel syntax. Virtual addresses are valid
# only for the specific privately supplied SONAME+hash checked below.
SDK = "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0"
HEADER = "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5"
BENCH = "039ae98d6f4840daeca07cb60775891e998a555ca8547327d1ce0f329fa40a1f"
BRIDGE = "5a6e8afc6cc117e0428172cd311086de79d249c626d29d4b38fe58461bea416e"

def lock(path, expected):
    data = path.read_bytes()
    ensure(sha256(data).hexdigest() == expected, f"unreviewed {path.name}")
    return data

def check_arguments(fields, initial_high_water=0):
    expected = [("C",8), ("A",8), ("B",8)] + [(name,4) for name in
        ("M","N","K","M_tile","N_tile","K_tile","reps")]
    ensure(initial_high_water == 0, "unknown or stale argument end")
    ensure(len(fields)==len(expected), "argument count")
    end = initial_high_water
    for (name, size, offset), shape in zip(fields,expected):
        ensure((name,size)==shape and offset==end and not offset%4, "argument order or overlap")
        end=max(end,offset+((size+3)&~3))
        ensure(end<=0x74, "exceeds smaller SDK limit")
    ensure(end==52, "total parameter size")
    return end//4

def inspect(sdk, header, bench, images):
    lock(sdk,SDK)
    lock(header,HEADER)
    source=lock(bench,BENCH).decode()
    bridge=lock(Path(__file__).with_name("mac.c"),BRIDGE).decode()
    data=blocks(images)
    ensure("bytes.size(), 0, 0, 0, symbol, true)" in source, "legacy registration")
    ensure("sizeof(mac_image),0,0,0,mac_entry,true)" in bridge, "candidate registration")
    args=re.findall(r"xpu_launch_argument_set\(&([\w>-]+), (\d+), off\);",source)
    ensure([a for a,_ in args]==["pd->c","pd->a","pd->b","pd->m","n","k",
                                 "mm","nn_tile","k_tile","reps"], "legacy setters")
    fields=[]
    pos=0
    for (_,n),name in zip(args,("C","A","B","M","N","K","M_tile","N_tile","K_tile","reps")):
        fields.append((name,int(n),pos))
        pos+=int(n)
    words=check_arguments(fields)
    checks={
      "xpu_create_sd_func":{0x9ace:"mov r12d,r8d",0x9b11:"mov DWORD PTR [rax+0x18],r12d"},
      "xpu_launch_argument_set":{0x9e3d:"mov r12,rdx",0x9e41:"mov rbp,rsi",
        0x9e45:"lea r14,[rbp+0x3]",0x9e49:"and r14,0xfffffffffffffffc",0x9e73:"test r12b,0x3",
        0x9e7d:"add r14,r12",0x9e89:"cmp r14,0x200",0x9f18:"cmp r14,0x74",
        0x9edc:"# 2cf48 ",0x9eec:"cmp r14,QWORD PTR [rax]",0x9eef:"jbe 9ef4 ",0x9ef1:"mov QWORD PTR [rax],r14"},
      "xpu_launch_config":{0x9df0:"# 2cfb8 ",0x9e03:"# 2cf00 ",0x9e15:"# 2cf58 "},
      "xpu_launch_param_dword_size":{0x9fb8:"# 2cf48 ",0x9fc8:"mov rax,QWORD PTR [rax]",0x9fcf:"shr rax,0x2"},
      "xpu_launch_async":{0xa851:"mov rbx,rdi",0xa894:"# 2cf48 ",0xa8a4:"mov rax,QWORD PTR [rax]",
        0xa8a7:"shr rax,0x2",0xa8ab:"mov DWORD PTR [rbx+0x18],eax",
        0xa8ec:"cmp WORD PTR [rbx+0x2],0x1",0xa8f1:"je aab8 ",0xaab8:"mov r13,rbx",
        0xab41:"# 2cf88 ",0xab58:"mov rsi,r13",0xab60:"call b9d0 ",
        0xa9e2:"# 2cf48 ",0xa9f2:"mov QWORD PTR [rax],0x0"},
      "queue_copy":{0xb9e2:"mov r12,rsi",0xba43:"movdqu xmm1,XMMWORD PTR [r12+0x10]",
        0xba75:"movaps XMMWORD PTR [rsp+0x20],xmm1"},
    }
    for name, expected in checks.items():
        which=(["--start-address=0xb9d0","--stop-address=0xba7f"] if name=="queue_copy"
               else ["--disassemble="+name])
        text=subprocess.check_output(["objdump","-d","-M","intel",*which,str(sdk)],text=True)
        instructions={int(v,16):" ".join(line.split()) for v,line in
                      re.findall(r"^\s*([0-9a-f]+):[ \t]+(.+)$",text,re.M)}
        for pc,pattern in expected.items():
            ensure(pattern in instructions.get(pc,""), f"unrecognized {name} at {pc:#x}")
        if name=="xpu_launch_config":
            ensure("2cf48 " not in text, "config touches size TLS")
    return {"kind":"static host ABI evidence only","sdk":SDK,"header":HEADER,
            "legacy_host":BENCH,"bridge":BRIDGE,"logical_image":digest(data[0][64:64+4056]),
            "padded_image":digest(data[0][64:-64]),"initial_param_dwords":0,
            "fields":fields,"shape":[128,64,64,32,64,64,1],"fresh_thread_param_dwords":words,
            "host_checks":{k:[hex(pc) for pc in v] for k,v in checks.items()},
            "device_execute_admitted":False,
            "limits":["successful setters on a clean thread only","no device instruction or DMA proof"]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("sdk","header","bench","images"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    print(json.dumps(inspect(a.sdk,a.header,a.bench,a.images),indent=2))
