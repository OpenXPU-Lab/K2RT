"""Share the pinned gate, driver checks, mock SDK and oracle with the native arm."""
from pathlib import Path
from hashlib import sha256
import sys

here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
base=here.parents[1]/"examples/bonsai"
def pinned(name,key):
    data=(base/name).read_bytes()
    if sha256(data).hexdigest()!=key:
        raise ValueError(f"review changes to {name} before regeneration")
    return data.decode("ascii")
def change(text,a,b):
    if text.count(a)!=1:
        raise ValueError("unmatched source anchor "+a)
    return text.replace(a,b)
gate=pinned("gate.c","e08ac3ca36e5ee60c51f6e558c974a6c0e4130d63872a0686daac40d8c81cf9f")
start=gate.index("    for (j.tile=0;")
end=gate.index("    k2rt_state_v1 state",start)
body=gate[gate.index("        struct sample *s=",start):end].removesuffix("    }\n")
body=change(body,"if (!j.limit) break;","if (!j.limit) return 0;")
body=change(body,"j.op.run(j.ctx,j.id[1],j.id[2],j.id[3],j.id[0])","j.op.run(j.ctx,x,w,y,j.id[0])")
driver=change((here/"driver.inc").read_text(),"    /* TILE_BODY */",body)
gate=gate[:start]+"    TRY(run_graph());\n"+gate[end:]
gate=change(gate,"static int process(void) {",driver+"\nstatic int process(void) {")
gate=change(gate,"    return report();","    return graph_report() || report();")
(out/"gate.c").write_text(gate)
(out/"pins.h").write_text(pinned("pins.h","a90ad2de15849ec98a140c5019c73344b7cb131348ac3224fedcff365aab2372"))
build=pinned("build.sh","216329185deb03ba6bba52a6f666902b9c96ba7f0f6379c3ef643cca4bf19908")
build=change(build,'cd "$(dirname "$0")/../.."','cd "$4"')
build=change(build,"src=examples/bonsai",'src="$out"\nwork="$5"')
build=change(build,"-Iinclude -Ibackends/kl1","-Iinclude -Ibackends/kl1 -Icompiler/iree_fleet")
build=change(build,'"${wrap[@]}" -L"$rel"','"${wrap[@]}" "$work/build/libfleet_hal.a" "$work/build/libiree.a" -ldl -L"$rel"')
build=build.replace('"$src/mock_', '"examples/bonsai/mock_')
build=change(build,'"$src"/{gate.c,pins.h,build.sh}','"$src"/{gate.c,pins.h,adapted.sh} compiler/iree_fleet/*')
(out/"adapted.sh").write_text(build)
