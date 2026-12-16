#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Overlay a 512-cell direct QSA candidate on a disposable prefill128 tree."""

from pathlib import Path
import argparse


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected source anchor {old!r}")
    return text.replace(old, new)


def graph(src):
    selector = src / "qsa_selector.hpp"
    callback = src / "qsa_direct.inc"
    runtime = src / "moe-main41.h"
    sel = replace(selector.read_text(), "cap>128", "cap>512")
    code = replace(callback.read_text(), "inline unsigned qsa_direct_cells_limit() {", """inline bool qsa_direct_tile_stream() {
    const auto *v=std::getenv("K2RT46_QSA_TILE_STREAM");
    return v && std::strcmp(v,"1")==0;
}

inline unsigned qsa_direct_cells_limit() {
    const auto *extended=std::getenv("K2RT46_QSA_DIRECT_512");
    if (extended && std::strcmp(extended,"1")==0) return 512;""")
    code = replace(code, "unsigned panels=0,peak_keys=0;", "unsigned panels=0,peak_keys=0,retained=0;")
    code = replace(code, "            for (size_t at=0;at<keys.size();at+=panel_slots) {", """            const size_t panel_count=(keys.size()+panel_slots-1)/panel_slots;
            const bool stream=qsa_direct_tile_stream() && panel_count>1;
            const size_t start_panel=panels;
            std::unique_ptr<qsa46::Panel[]> tile;
            std::vector<std::array<bool,panel_rows>> active_rows;
            if (stream) {
                tile=std::make_unique<qsa46::Panel[]>(panel_count);
                active_rows.resize(panel_count);
            }
            for (size_t at=0;at<keys.size();at+=panel_slots) {""")
    code = replace(code, """                *panel={};
                require(qsa46::pack(*panel,""", """                auto &current=stream?tile[panels-start_panel]:*panel;
                if (!stream) current={};
                require(qsa46::pack(current,""")
    code = replace(code, """                runtime().compute_qsa_direct(*panel);
                ++panels;
                if (merged) for (unsigned r=0;r<n;++r) if (active[r]) merged->add(*panel,r);
            }""", """                if (stream) {
                    active_rows[panels-start_panel]=active;
                } else {
                    runtime().compute_qsa_direct(current);
                    if (merged) for (unsigned r=0;r<n;++r) if (active[r]) merged->add(current,r);
                }
                ++panels;
            }
            if (stream) {
                runtime().compute_qsa_direct_tile(tile.get(),panel_count);
                retained+=static_cast<unsigned>(panel_count-1);
                for (size_t i=0;i<panel_count;++i)
                    for (unsigned r=0;r<n;++r)
                        if (active_rows[i][r]) merged->add(tile[i],r);
            }""")
    code = replace(code, "        const auto commands=3*panels;", """        if (qsa_direct_tile_stream())
            std::fprintf(stderr,"K46 qsa_tile layer=%zu rows=%u panels=%u retained=%u\\n",
                         static_cast<size_t>(id-1),live,panels,retained);
        const auto commands=3*panels;""")
    api = runtime.read_text()
    api = replace(api, "    Qsa qsa_direct_=nullptr;", """    Qsa qsa_direct_=nullptr;
    using QsaTile=int(*)(void *,qsa46::Panel *,size_t);
    QsaTile qsa_direct_tile_=nullptr;""")
    api = replace(api, "        qsa_direct_=nullptr;", "        qsa_direct_=nullptr;\n        qsa_direct_tile_=nullptr;")
    start = api.index("        prepare();", api.index("    void compute_qsa_direct("))
    end = api.index("        if (!qsa_direct_)", start)
    api = replace(api, "    void compute_qsa_direct(qsa46::Panel &panel) {", """
    void compute_qsa_direct_tile(qsa46::Panel *panel,size_t count) {
""" + api[start:end] + """        if (!qsa_direct_tile_)
            qsa_direct_tile_=symbol<QsaTile>("k2rt46_qsa_tile_v1");
        require(qsa_direct_tile_(session_,panel,count)==0,"QSA direct tile provider failed");
    }

    void compute_qsa_direct(qsa46::Panel &panel) {""")
    for path, text in ((selector, sel), (callback, code), (runtime, api)):
        path.write_text(text, encoding="utf-8", newline="\n")


def owner(src):
    owner_path = src / "qsa_owner.inc"
    resident = src / "resident.cpp"
    code = owner_path.read_text()
    code = replace(code, "int qsa_run(qsa46::Panel *p,bool diagnostic=true) {",
                   "int qsa_run(qsa46::Panel *p,bool diagnostic=true,bool retained=false) {")
    code = replace(code, "    constexpr auto prefix=offsetof(P,scores);",
                   """    constexpr auto prefix=offsetof(P,scores);
    constexpr auto first=offsetof(P,k), last=offsetof(P,qk);
    const size_t from=retained?first:0, size=retained?last-first:prefix;""")
    code = replace(code, "sent=prefix+received;", "sent=size+received;")
    code = replace(code, '    rc(k2rt_v04_upload(s,0,qsa_slot_,0,p,prefix),"QSA inputs");',
                   '''    rc(k2rt_v04_upload(s,0,qsa_slot_,from,
                       reinterpret_cast<const unsigned char *>(p)+from,size),"QSA inputs");''')
    code += """
int qsa_run_tile(qsa46::Panel *panel,size_t count) {
    check(panel && count>=2 && count<=16,"QSA tile extent");
    for (size_t i=1;i<count;++i) {
        const auto &first=panel[0];
        const auto &next=panel[i];
        check(!std::memcmp(first.q.data(),next.q.data(),sizeof(first.q)) &&
              first.qk==next.qk && first.sm==next.sm && first.pv==next.pv,"QSA retained input identity");
    }
    for (size_t i=0;i<count;++i)
        if (const int rc=qsa_run(panel+i,false,i!=0)) return rc;
    return 0;
}
"""
    entry = """
extern "C" int k2rt46_qsa_tile_v1(void *ptr,qsa46::Panel *panel,size_t count) try {
    auto *p=static_cast<Session*>(ptr);
    return p?p->invoke([&]{return p->owner.qsa_run_tile(panel,count);}):-1;
} catch(...){return -1;}
"""
    resident_code = resident.read_text()
    if resident_code.count('extern "C" int k2rt46_qsa_direct_v1(') != 1 or 'k2rt46_qsa_tile_v1' in resident_code:
        raise ValueError("expected direct QSA owner")
    owner_path.write_text(code,encoding="utf-8",newline="\n")
    resident.write_text(resident_code+entry,encoding="utf-8",newline="\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("graph","owner"))
    p.add_argument("src",type=Path)
    a=p.parse_args()
    {"graph":graph,"owner":owner}[a.part](a.src)
