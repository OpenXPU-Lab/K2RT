# SPDX-License-Identifier: Apache-2.0
"""Apply HC rows after the unified HC40/QSA provider or graph overlays."""
import argparse
from pathlib import Path

HERE=Path(__file__).resolve().parent


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("HC rows overlay anchor: "+old[:88])
    return text.replace(old,new)


def owner(src):
    native=src/"resident.cpp"
    baseline=src/"owner-hc46.inc"
    text=native.read_text(encoding="utf8")
    if not all(x in text for x in ("K2RT52_OVERLAP","k2rt46_hc_shared_host_v1","k2rt46_gdn_v1","k2rt46_qsa_direct_v1")):
        raise ValueError("expected unified HC40/GDN/QSA stage")
    resident=once(text,'#include "owner-hc46.inc"','#include "owner-hc46.inc"\n#include "hc_rows.inc"')
    if '#include "stream_batch.h"' not in resident:
        resident='#include "stream_batch.h"\n'+resident
    resident+="""
extern "C" int k2rt46_hc_shared_rows_v1(void *ptr,uint32_t layer,uint32_t role,uint32_t rows,
                                      const float *x,float *out) try {
    auto *p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.hc_rows_run(layer,role,rows,x,out);}):-1;
} catch(...){return -1;}
"""
    code=baseline.read_text(encoding="utf8")
    code=once(code,'    if(!enabled || std::strcmp(enabled,"1")) return;',
        '    if(!enabled || std::strcmp(enabled,"1")) return;\n'
        '    const auto * rows_env=std::getenv("K2RT46_HC_ROWS");\n'
        '    hc_rows_enabled=rows_env && std::strcmp(rows_env,"1")==0;')
    code=once(code,"p.size=hc46_plan::arena[pd]+hc46_plan::scratch;",
              "p.size=hc46_plan::arena[pd]+hc46_plan::scratch+(hc_rows_enabled?hc_rows_extra:0);")
    anchor='        std::fprintf(stderr,"K46 HC/shared arena'
    code=once(code,anchor,'''        if(hc_rows_enabled){
            const auto offset=p.size-hc_rows_i;
            upload(pd,{p.id,offset,hc_rows_i},Bytes(hc_rows_i,0));
            std::fprintf(stderr,"K46 HC rows storage pd=%u bytes=%llu tile=8 upload=%llu\\n",
                pd,U(hc_rows_extra),U(hc_rows_i));
        }
'''+anchor)
    dst=src/"hc_rows.inc"
    if dst.exists():
        raise ValueError("HC rows already staged")
    dst.write_bytes((HERE/dst.name).read_bytes())
    baseline.write_bytes(code.encode())
    native.write_bytes(resident.encode())


def graph(src):
    rt=src/"moe-main41.h"
    project=src/"models/qwen4exp.cpp"
    header=src/"hc-shared46.h"
    r=rt.read_text(encoding="utf8")
    if not all(x in r for x in ("k2rt46_gdn_v1","k2rt46_hc_shared_host_v1","k2rt46_top8_rows_v1")):
        raise ValueError("expected unified HC40 graph")
    r=once(r,"    int finish() {","""    void hc_shared_rows(uint32_t layer, uint32_t role, uint32_t rows,
                        const float * x, float * y) {
        prepare();
        const std::lock_guard<std::mutex> lock(mutex_);
        require(library_ != nullptr, "provider is not enabled");
        using Call = int (*)(void *, uint32_t, uint32_t, uint32_t, const float *, float *);
        const auto call = symbol<Call>("k2rt46_hc_shared_rows_v1");
        if (!session_) {
            const int status = open_(config().path.c_str(), &session_);
            require(status == 0 && session_ != nullptr, "provider open failed");
        }
        require(call(session_, layer, role, rows, x, y) == 0, "provider rejected HC/shared rows");
    }

    int finish() {""")
    h=header.read_text(encoding="utf8")
    h=once(h,"#include <cstdlib>","#include <cstdlib>\n#include <vector>")
    h=once(h,"    return layer >= 0 && layer < 40 && rows == 1 &&",
              '''    const auto * batch = std::getenv("K2RT46_HC_ROWS");
    const bool multi = batch && batch[0] == '1' && batch[1] == 0;
    return layer >= 0 && layer < 40 && (rows == 1 || (multi && rows > 1 && rows <= 4096)) &&''')
    h=once(h,"        std::array<float, 8192> x{};",'''        const auto rows = src->ne[1];
        if (rows > 1) {
            const unsigned width = role == 2 ? 2048 : 8192;
            const unsigned output = role == 2 ? 2048 : 2112;
            k2rt_main41::require(rows <= 4096 && weight(src, GGML_TYPE_F32, width, rows) &&
                ggml_nbytes(dst) == static_cast<size_t>(output*rows)*sizeof(float),"HC/shared rows shape");
            std::vector<float> x(static_cast<size_t>(rows)*width);
            std::vector<float> y(static_cast<size_t>(rows)*output);
            ggml_backend_tensor_get(src, x.data(), 0, ggml_nbytes(src));
            k2rt_main41::runtime().hc_shared_rows(layer, role, static_cast<unsigned>(rows), x.data(), y.data());
            ggml_backend_tensor_set(dst, y.data(), 0, ggml_nbytes(dst));
            return;
        }
        std::array<float, 8192> x{};''')
    h=once(h,"    GGML_ASSERT(weight(x, GGML_TYPE_F32, role == 2 ? 2048 : 8192, 1));",
              """    const auto rows = x->ne[1];
    GGML_ASSERT(rows >= 1 && rows <= 4096);
    GGML_ASSERT(weight(x, GGML_TYPE_F32, role == 2 ? 2048 : 8192, rows));
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    if (rows > 1) {
        ggml_tensor * args[] = {x};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, role == 2 ? 2048 : 2112*rows,
                             role == 2 ? rows : 1, 1, 1, args, 1, compute, 1, &roles[3*layer+role]);
    }""")
    q=project.read_text(encoding="utf8")
    q=once(q,"""            auto * mix = ggml_view_2d(ctx0, out, 2048, 1, out->nb[1], 0);
            auto * injection = ggml_view_2d(ctx0, out, 4, 1, out->nb[1], 8192);""",
           """            const size_t y_stride = nt == 1 ? out->nb[1] : 8192;
            const size_t i_stride = nt == 1 ? out->nb[1] : 256;
            auto * mix = ggml_view_2d(ctx0, out, 2048, nt, y_stride, 0);
            auto * injection = ggml_view_2d(ctx0, out, 4, nt, i_stride, 8192*nt);""")
    rt.write_bytes(r.encode())
    project.write_bytes(q.encode())
    header.write_bytes(h.encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("owner","graph"))
    parser.add_argument("source",type=Path)
    a=parser.parse_args()
    {"owner":owner,"graph":graph}[a.kind](a.source)
