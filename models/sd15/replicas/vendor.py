"""Derive the XDNN-only graph from the pinned W53 and W6 archives."""
import argparse
import hashlib
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if __package__:
    from ..import_sources import import_tree, replace_once
else:
    sys.path.insert(0, str(HERE.parent))
    from import_sources import import_tree, replace_once


def splice(text, start, end, body=""):
    left = text.index(start)
    right = text.index(end, left + len(start))
    return text[:left] + body + text[right:]


def spatial(s):
    # Retain the archive's SDK path and its CFG sharing/operation order.
    s = splice(s, "// Device-wide L3", "inline void attention",
               "static size_t attention_tiles=0, ff_calls=0;\n")
    s = splice(s, "    const char* choice=", "    const int d=c/heads",
               "    constexpr int requested=512;\n")
    s = splice(s, "    // W46", '    linear(e,prefix+".to_k"')
    s = splice(s, "    if(e.cross_mode", "    Buffer<float> kh(")
    s = splice(s, "    const char* l3_mode=", "    for(int sample=", """    constexpr int group=heads;
    Buf hbm_scores(size_t(heads)*tile*keys), hbm_prob(size_t(heads)*tile*keys);
    float *scores=hbm_scores.p,*prob=hbm_prob.p;
""")
    s = splice(s, "            if(e.native_qk", "            check((sdk::fc_batched")
    s = splice(s, "            if (e.native_softmax", "                check(sdk::softmax")
    s = splice(s, "            }\n            }\n",
               "            check((sdk::fc_batched", "            ++attention_tiles;\n")
    s = replace_once(s, "if(l3.p||!defer())", "if(!defer())")
    s = replace_once(s, "    l3.release_after_wait();", "")
    return splice(s, "    if(e.geglu_enabled", "    Buffer<float> both", "    ++ff_calls;\n")


def engine(s, unet):
    s = s[:s.index("int main(int argc")]
    s = replace_once(s, '#include "arena_adapter.h"', '#include "placement.h"\n#include "replica_arena.h"')
    if unet:
        s = splice(s, "// W40", "static int g_defer_wait")
        s = splice(s, '#include "resident.h"', "    sdk::Context* s;", "struct Engine{\n")
        s = splice(s, "geglu.reset();", "for(auto& kv:weights)")
    return s


def entry(s, unet):
    s = s[s.index('#include "unet.cpp"'):]
    s = replace_once(s, "#undef main", "")
    s = replace_once(s, 'check(xpu_set_device(0),"' + ("device" if unet else "card") + '");',
                     "bind_replica();")
    s = replace_once(s, "scratch.clear();return", 'scratch.clear();attest("exit");return')
    s = replace_once(s, "catch(const std::exception& e){std::fprintf",
                     'catch(const std::exception& e){scratch.unwind();std::fprintf')
    if unet:
        s = splice(s, "    e.native_softmax=", "    const auto upload=", "    w26::enabled=true;\n")
        s = splice(s, '    printf("native_softmax_calls', "    return 0;", r'''    using namespace spatial_transformer;
    std::printf("xdnn_attention_tiles=%zu xdnn_ff=%zu im2col_conv_calls=%zu\n",attention_tiles,ff_calls,w26::calls);
    if(attention_tiles!=4320 || ff_calls!=320 || w26::calls!=520)throw std::runtime_error("XDNN route counts");
''')
    return s


def arena(s):
    s = replace_once(s, '#include "k2rt_native_arena.h"', '#include "k2rt_native_wait.hpp"')
    s = replace_once(s, 'checked(k2rt_native_arena_open_kl1(capacity,&pool),"open");',
                     '''unsigned attempts=0;
            auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
            int rc=k2rt::native_arena_open_until(capacity,&pool,deadline,attempts);
            std::fprintf(stderr,"scratch_admission pd=%d attempts=%u rc=%d\\n",selected_pd(),attempts,rc);
            checked(rc,"open");''')
    s = replace_once(s, "peak_reserved=allocated=capacity;", 'attest("arena");\n            peak_reserved=allocated=capacity;')
    s = replace_once(s, '        checked(api.close(&pool),"close");', r'''        if(s.failed || s.live || s.retired || s.physical_allocs!=1 || s.largest_free!=capacity)
            throw std::runtime_error("incomplete scratch drain");
        checked(api.close(&pool),"close");''')
    return replace_once(s, "    void clear() {", r'''    void unwind() noexcept {
        if(pool && live.empty() && !in_use){
            int rc=api.close(&pool);
            std::fprintf(stderr,"scratch_unwind rc=%d closed=%d\n",rc,!pool);
        }
    }
    void clear() {''')


def pipeline(s):
    s = splice(s, 'env["LD_LIBRARY_PATH"]=', 'input_names=')
    s = replace_once(s, 'require(all(prep.get("hash_matches",{}).values()),"input mismatch against reference request")',
                     '''require(prep["seed"]==args.seed and prep["steps"]==20 and prep["cfg"]==7.5,"request identity")
            if args.seed==20261109:
                require(set(prep["hash_matches"])==set(input_names) and all(prep["hash_matches"].values()),"reference mismatch")''')
    s = replace_once(s, "process_to_png_s=(time.monotonic_ns()-", "png_ns=time.monotonic_ns()\n    process_to_png_s=(png_ns-")
    s = replace_once(s, "dict(process_to_png_s=", "dict(png_ns=png_ns,pid=os.getpid(),worker_pid=worker.pid,process_to_png_s=")
    return s


def generate(archives, out):
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "import"
        import_tree(archives, tree, device_sampler=True)
        out.mkdir(parents=True, exist_ok=False)
        for part in ("unet", "vae"):
            unet = part == "unet"
            folder = out / part
            folder.mkdir()
            files = ["unet.cpp", "spatial.h", "upsample.h"]
            files += (["upload.h", "conv_im2col.h", "trajectory.cpp", "pipeline.py", "prepare.py", "tokenizer.json"]
                      if unet else ["vae.cpp"])
            for name in files:
                src = tree / part / name
                data = src.read_bytes()
                if name == "unet.cpp":
                    data = engine(data.decode(), unet).encode()
                elif name == "spatial.h" and unet:
                    data = spatial(data.decode()).encode()
                elif name in ("trajectory.cpp", "vae.cpp"):
                    data = entry(data.decode(), unet).encode()
                elif name == "pipeline.py":
                    data = pipeline(data.decode()).encode()
                (folder / name).write_bytes(data)
        (out / "replica_arena.h").write_bytes(arena((HERE.parent / "arena_adapter.h").read_text()).encode())
        for path in sorted(out.rglob("*")):
            if path.is_file():
                data = path.read_bytes()
                if re.search(rb"xpu_(create_sd_func|launch|set_device\(0)|XPU_MEM_L3|SD15_\w+_BIN|\.entry\b", data):
                    raise ValueError("forbidden SDK escape " + str(path))
                print(hashlib.sha256(data).hexdigest(), path.relative_to(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.archives, args.output)
