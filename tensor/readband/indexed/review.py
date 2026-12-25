"""Offline static validation for complete KL1 tile images and compiler receipts."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from review_row_kernel import INST, digest, extract_kernel, need, symbol

OPS=set("add addi and andi beq bne cfg_haddr core_id j l_gm2lm load_param lw_lm mfence or ori ret rset s_lm2gm seteq setgt setlt sll slli srli sw_lm".split())
def review(folder):
    log=(folder/"build.log").read_text(encoding="ascii")
    pins=json.loads((HERE/"images.lock.json").read_bytes())
    need(digest((HERE/"tile.xpu").read_bytes())==pins["source_sha256"],"source changed since independent build")
    need("/pkg: OK" in log and "144 cases, 6 linked implementations" in log,"missing build or numerical controls")
    results={}
    for family in ("gather","scatter","transpose"):
        for mode in ("line","bulk"):
            name=family+"_"+mode
            data={ext:(folder/(name+"."+ext)).read_bytes() for ext in ("ll","elf","bin","asm","sections")}
            for ext,b in data.items():
                need(digest(b)==pins["artifacts"][name+"."+ext] and digest(b)+"  /out/"+name+"."+ext in log,
                     "disassembly, code or build ledger differs from independent build")
            code=extract_kernel(data["elf"])
            section,pc,_,thunk=symbol(data["elf"],"_start",2,wide=False)
            code_section,at,_,body=symbol(data["elf"],name,2,wide=False)
            need(section==code_section=="KERNEL" and pc==0 and at==4 and thunk==bytes.fromhex("040000f0")
                 and code==data["bin"]==thunk+body and code.endswith(bytes.fromhex("010000fc")),"linked code identity")
            lines=INST.findall(data["asm"].decode("ascii"))
            need([int(addr,16) for addr,*_ in lines]==list(range(0,len(code),4)) and
                 b"".join(bytes.fromhex(row[1]) for row in lines)==code,"incomplete disassembly")
            ops=[row[2] for row in lines]
            need(set(ops)<=OPS and ops[-1]=="ret" and "RELOCATION RECORDS" not in data["sections"].decode(),"instruction or relocation")
            counts=Counter(ops)
            for i,op in enumerate(ops):
                if op in ("l_gm2lm","s_lm2gm"):
                    follow=ops[i+1:i+5]
                    need("mfence" in follow and set(follow[:follow.index("mfence")])<={"addi","andi"},"unfenced DMA")
            ir=data["ll"].decode()
            index_arg="i32 addrspace(1)* nocapture readnone %1" if family=="transpose" else "i32 addrspace(1)* %1"
            need(f"@{name}(i32 addrspace(1)* %0, {index_arg}, i32 addrspace(1)* %2, i32 %3)" in ir,"kernel argument layout")
            widths=list(map(int,re.findall(r"call void @llvm.xpu.gm2lm[^\n]*, i32 (\d+)\)",ir)))
            need(widths==([64] if family!="transpose" else [])+[1024 if mode=="bulk" else 64] and
                 re.findall(r'call void asm sideeffect "s_lm2gm[^\n]*\(i32 (\d+),',ir)==["1024"],"DMA width")
            results[name]=dict(bytes=len(code),sha256=digest(code),upload_sha256=digest(code+bytes(-len(code)%64)),
                gm_read_sizes=widths,gm_write_size=1024,instructions=dict(sorted(counts.items())),
                validated="static binary and separate CPU source differential",device_authorized=False)
    return results

if __name__=="__main__":print(json.dumps(review(Path(sys.argv[1])),indent=2))
