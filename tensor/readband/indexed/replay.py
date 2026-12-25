"""Differentially replay the actual linked indexed movement instructions without physical hardware."""
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
import sys
from review import HERE,INST,need,review
sys.path.insert(0,str(HERE.parents[1]/"bf16_gqa"))
from replay_image import replay


def test(folder):
    results=review(folder)
    rng=random.Random(11829)
    layouts=[(0x1100020000,0x2200040000,0x3300060000),(0x11ffffffc0,0x22ffffffc0,0x33ffffffc0)]
    for name,receipt in results.items():
        family,mode=name.split("_")
        asm=(folder/(name+".asm")).read_text()
        # review() bound every opcode and operand line's raw word to the linked ELF.
        program=[(ins,a.strip().split(" <")[0].split(", ")) for _,_,ins,a in INST.findall(asm)][1:]
        frame=-int(program[2][1][2])
        need(program[:2]==[("rset",["zero"]),("addi",["sp","zero","16256"])] and 0<frame<16256,"local frame")
        total_steps=total_dma=cases=0
        for n,declared,cores,bad in ((1,1,16,False),(3,3,16,True),(17,17,16,False),(1,65537,16,False),(3,3,15,False)):
            src=rng.randbytes(1024*n)
            perms=[];index=bytearray()
            for t in range(n):
                perm=list(range(16));rng.shuffle(perm)
                if bad and t==1:perm[3]=32
                perms.append(perm);index.extend(struct.pack("<16I",*perm))
            expected=bytearray([0xa5])*(1024*n)
            valid=0
            for t,perm in enumerate(perms):
                if cores!=16 or declared>65536 or (family!="transpose" and max(perm)>15):continue
                valid+=1
                for r in range(16):
                    for c in range(16):
                        src_word=t*256+(perm[r] if family=="gather" else r)*16+c
                        dest_word=t*256+(c*16+r if family=="transpose" else (perm[r] if family=="scatter" else r)*16+c)
                        expected[4*dest_word:4*dest_word+4]=src[4*src_word:4*src_word+4]
            for bases in layouts:
                dst=bytearray([0xa5])*(1024*n)
                moves=[]
                for cl in range(4):
                    for core in range(16):
                        ops,steps=replay(program,cl,core,(src,index,dst),bases,extra_params=(declared,),
                                         stack=(16256-frame,16256),cores=cores)
                        moves.extend(ops);total_steps+=steps
                need(dst==expected,"linked output differs from independent tile oracle")
                sizes=[sum(b for region,_,b in moves if region==i) for i in range(3)]
                nr=[sum(1 for region,_,_ in moves if region==i) for i in range(3)]
                expected_indices=n if cores==16 and declared<=65536 and family!="transpose" else 0
                need(sizes==[valid*1024,64*expected_indices,valid*1024] and
                     nr==[valid*(1 if mode=="bulk" else 16),expected_indices,valid],"different modeled DMA path")
                cases+=1;total_dma+=len(moves)
        receipt.update(case_layouts=cases,simulated_instructions=total_steps,simulated_dma=total_dma,device_elapsed_ns=None)
    return results

if __name__=="__main__":print(json.dumps(test(Path(sys.argv[1])),indent=2))
