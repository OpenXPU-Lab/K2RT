"""Validate new hot graph independently before emitting exact replay bytes."""
from fixture import BUILD,EVIDENCE,SRC,validate,check,sha
from gfx_review import PINS_FULL
import sys,struct,json
import os
from pathlib import Path
sys.path.insert(0,str(SRC/"runtime/moe"))
from reference import grids,project
from iq_native import pack

def compare(root):
    a=EVIDENCE/"a1"
    x,w,y=[(root/(f+".bin")).read_bytes() for f in ("request","arena","result")]
    check(list(map(sha,[x,w,y]))==PINS_FULL,"GFX input")
    raw=(root/"activation.f32").read_bytes()
    check(sha(raw)=="0f38614f99c9439211a3bcbf1326f69118998ba96044f246693072a5a9886e0b","activation")
    before=(Path(os.environ["K2RT_EXPERT_FIXTURE"]).resolve(strict=True)/"code.down.input").read_bytes()
    check(sha(before)=="0b285f297d05765dea9b809aa50fc6c82e3f7f673ee96dd0a317cceb1f78a4cf","old activation")
    old=(a/"full-request.bin").read_bytes()
    nt,p=validate(x,w,len(y))
    check(nt==64 and p==[3,2,6,7,1,0,5,4] and (a/"full-arena.bin").read_bytes()==w,"mapping")
    tab=grids(Path(os.environ["K2RT_GGML_HEADER"]).resolve(strict=True))
    changes=[];rejections=0;deltas=[]
    for i in range(8):
        start=2112+i*640
        row=struct.unpack_from("<512f",raw,i*2048)
        past=struct.unpack_from("<512f",before,i*2048)
        check(pack(row)==x[start:start+584] and pack(past)==old[start:start+584],"Q8_K activation replay")
        diffs=[abs(a-b) for a,b in zip(row,past)]
        deltas.extend(diffs)
        for b in range(2):
            j=start+292*b
            check(x[j+4:j+292]==old[j+4:j+292],"Q8_K payload")
            peak=lambda r:max(r[256*b:256*b+256],key=abs)
            if x[j:j+4]!=old[j:j+4]:
                check(x[j+1:j+4]==old[j+1:j+4] and peak(past)!=peak(row),"scale cause")
                changes.append([i,b,j,peak(past),peak(row),old[j:j+4].hex(),x[j:j+4].hex()])
                wrong=x[:j]+old[j:j+4]+x[j+4:]
                check(sha(wrong)!=PINS_FULL[0],"stale legal scale")
                rejections+=1
            for bad in (0x7fc00000,0x7f800000,0x80000001,0):
                try:validate(x[:j]+struct.pack("<I",bad)+x[j+4:],w,len(y))
                except ValueError:rejections+=1
                else:raise ValueError("bad scale accepted")
        arena=w[p[i]*270336:(p[i]+1)*270336]
        check(struct.pack("<2048f",*project(arena,row,2048,"IQ2_XXS",tab))==y[i*8192:i*8192+8192],"oracle")
    check(len(changes)==sum(a!=b for a,b in zip(x,old))==12,"unexpected byte delta")
    old_y=(a/"full-result.bin").read_bytes()
    out_diffs=[abs(a-b) for a,b in zip(struct.unpack("<16384f",old_y),struct.unpack("<16384f",y))]
    return dict(pins=PINS_FULL,changed_scales=changes,invalid_scale_trials=rejections-12,
                stale_identity_trials=12,activation_changes=sum(v!=0 for v in deltas),
                activation_max_abs=max(deltas),output_changes=sum(v!=0 for v in out_diffs),
                output_max_abs=max(out_diffs),oracle_words=16384,q8_match_bytes=4672)

if __name__=="__main__":
    root=BUILD/"evidence/device/qwen-gfx-01/qwen"
    details=compare(root)
    out=EVIDENCE/"gfxdata"
    out.mkdir(exist_ok=False)
    for f in ("request.bin","arena.bin","result.bin"):
        (out/("full-"+f)).write_bytes((root/f).read_bytes())
    (out/"comparison.json").write_text(json.dumps(details,indent=2)+"\n")
    print(json.dumps(details))
