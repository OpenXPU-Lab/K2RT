# SPDX-License-Identifier: Apache-2.0
"""Apply to a fresh MOE53 stage before the joint GDN and cache overlays."""
from pathlib import Path
from hashlib import sha256
import sys

def once(t, a, b):
    if t.count(a)!=1: raise ValueError(a)
    return t.replace(a,b)

def resident(t):
    t=once(t,'    uint64_t bind_image(unsigned pd,const plan::Image &im,bool sdnn){\n        const auto b=asset(im.file,im.bytes,im.sha);','''    uint64_t bind_image(unsigned pd,const plan::Image &im,bool sdnn){
        return bind_payload(pd,im,sdnn,asset(im.file,im.bytes,im.sha));
    }
    uint64_t bind_payload(unsigned pd,const plan::Image &im,bool sdnn,const Bytes& b){
        check(b.size()==im.bytes,"image bytes");''')
    t=once(t,'uint64_t work_start=0;', 'uint64_t work_start=0, wide_start=0;')
    t=once(t,',extra[9],extra[10],extra[11]','')
    t=once(t,'            a.endpoints[r*20+i]=!r || shared ? as_row(views[pd][i]) : take(slot_bytes[i]);','''            if(r==16 && i==0) a.work_start=off;
            // The original 16 rows are unchanged. For extra rows, a scalar
            // projection consumes its P before the next projection starts.
            const bool product=i==size_t(Slot::gu_p) || i==size_t(Slot::down_p);
            a.endpoints[r*20+i]=!r || shared ? as_row(views[pd][i])
                : take(r>=16 && product ? slot_bytes[i]/expert_count : slot_bytes[i]);''')
    t=once(t,'constexpr uint64_t max_group_bytes=1705728, max_groups=64;', '''// One private scratch set per used width. A whole group scatters
        // into row-owned outputs before any later group can overwrite it.
        constexpr uint64_t wide_bytes=4*81920+60*(320+262144+4096+128+131072+8192);
        constexpr uint64_t max_group_bytes=1705728, max_groups=32;''')
    t=once(t,'off==106704384 && off+max_groups*max_group_bytes','''a.work_start==53452288 && off==62664192 &&
              off+wide_bytes<=pools[plan::workspace[pd]].size &&
              a.work_start+max_groups*max_group_bytes''')
    t=once(t,'        a.work_start=off;\n        a.initialized','        a.wide_start=off;\n        a.initialized')
    t=once(t,'    void bind46(unsigned pd,uint64_t off){\n        constexpr plan::Image images[]={','''    Bytes lazy_bytes[3];
    inline static constexpr plan::Image row_images[]={''')
    start=t.index('        uint64_t h[12]{};')
    stop=t.index('    int run_rows(',start)
    t=t[:start]+'''    void bind46(unsigned pd,uint64_t off){
        static_assert(std::size(row_images)==12);
        uint64_t h[9]{};
        for(size_t i=0;i<9;++i) h[i]=bind_image(pd,row_images[i],i==1 || i==5 || i==7);
        if(pd==0) for(size_t i=0;i<3;++i){
            const auto& im=row_images[9+i];
            lazy_bytes[i]=asset(im.file,im.bytes,im.sha);
        }
        layout46(pd,off,h);
    }
    static unsigned width54(const int32_t* ids,size_t left){
        if(left>=32){
            unsigned char frequency[256]{};
            for(size_t j=0;j<32*8;++j){
                const auto id=uint32_t(ids[j]);
                check(id<256,"wide route");
                if(++frequency[id]==32) return 32;
            }
        }
        return unsigned(std::min<size_t>(16,left));
    }
    // Invoked on the owner only, with no live K52 worker or pending launch.
    // A partial bind poisons the session. No retry or fallback is allowed.
    void ensure54(unsigned pd){
        auto& a=rows_plan[pd];
        if(a.handles[16]) return;
        const auto begin=ns();
        k2rt_v04_report b{},e{};
        rc(k2rt_v04_report_state(s,&b),"lazy pre");
        check(idle(b,3) && b.allocations==ready_report.allocations &&
              b.releases==ready_report.releases && b.bindings==ready_report.bindings &&
              b.code_h2d_bytes==ready_report.code_h2d_bytes &&
              b.code_d2h_bytes==ready_report.code_d2h_bytes,"lazy resources");
        uint64_t h[3]{};
        for(unsigned i=0;i<3;++i){
            h[i]=bind_payload(pd,row_images[9+i],i==0,lazy_bytes[i]);
            check(h[i]!=kernels[pd].decode12 &&
                  std::find(a.handles,a.handles+16,h[i])==a.handles+16 &&
                  std::find(h,h+i,h[i])==h+i,"lazy duplicate");
        }
        rc(k2rt_v04_report_state(s,&e),"lazy post");
        check(idle(e,3) && e.allocations==b.allocations+3 && e.bindings==b.bindings+3 &&
              e.code_h2d_bytes==b.code_h2d_bytes+18240 && e.code_d2h_bytes==b.code_d2h_bytes+18240 &&
              e.releases==b.releases && e.launches==b.launches && e.waits==b.waits &&
              e.launch_attempts==b.launch_attempts && e.copy_bytes==b.copy_bytes &&
              e.h2d_bytes==b.h2d_bytes && e.d2h_bytes==b.d2h_bytes,"lazy delta");
        ready_report.allocations=e.allocations;
        ready_report.bindings=e.bindings;
        ready_report.code_h2d_bytes=e.code_h2d_bytes;
        ready_report.code_d2h_bytes=e.code_d2h_bytes;
        std::copy_n(h,3,a.handles+16);
        std::fprintf(stderr,"K54 bind pd=%u images=3 bytes=18240 ns=%llu\\n",pd,U(ns()-begin));
    }

'''+t[stop:]
    t=once(t,'        // Keep y untouched', '''        if(!a.handles[16]) for(size_t start=0;start+32<=rows;start+=16){
            if(width54(ids+8*start,rows-start)==32){ ensure54(pd); break; }
        }
        // Keep y untouched''')
    t=t[:t.index('            // Route validation above')]+'''            const unsigned n=width54(ids+first*8,rows-first);
'''+t[t.index('            uint32_t route[256]'): ]
    t=once(t,'uint64_t off=a.work_start;', '''uint64_t off=n==32?a.wide_start:a.work_start;
            int first_job[4]={-1,-1,-1,-1};''')
    t=once(t,'                for(unsigned i=0;i<std::size(bytes);++i) work[8*groups+i]=take(bytes[i]);','''                auto& prev=first_job[width==4?0:width==8?1:width==16?2:3];
                if(n==32 && prev>=0) std::copy_n(work+8*prev,8,work+8*groups);
                else {
                    prev=int(groups);
                    for(unsigned i=0;i<std::size(bytes);++i) work[8*groups+i]=take(bytes[i]);
                }''')
    return t

def dispatch(t):
    t=once(t,'size_t rows, jobs;', 'size_t rows, jobs;\\n    bool compact;'.replace('\\n','\n'))
    t=once(t,'size_t capacity, bool mixed) {','size_t capacity, bool mixed, bool resident=false) {\\n    b.compact=resident && b.rows==32;'.replace('\\n','\n'))
    t=once(t,'i<K2RT_MOE45_HANDLE_COUNT;', 'i<(resident && b.rows<=16 ? 16 : K2RT_MOE45_HANDLE_COUNT);')
    t=once(t,'// All aliases refer to whole identical read-only views. Only repetitions\n    // of the same semantic role may overlap. Validate even unused scratch.', '''// Published standalone ABI retains disjoint storage. Internal 32-row
    // tickets alone may recycle complete, same-width scratch sets in order.''')
    t=once(t,'if (!shared && !add(v,slot_bytes[i]))','''const bool product=i==index(Slot::gu_p) || i==index(Slot::down_p);
            const auto bytes=b.compact && r>=16 && product ? slot_bytes[i]/expert_count : slot_bytes[i];
            if (!shared && !add(v,bytes))''')
    t=once(t,'    // In row-major order,','    size_t first[33]{};\n    // In row-major order,')
    t=once(t,'            if (!add(v,scratch_size(slot,lanes))) return false;\n        }','''            if (b.compact && first[lanes]) {
                if (!same_view(v,b.scratch[8*(first[lanes]-1)+slot])) return false;
            } else if (!add(v,scratch_size(slot,lanes))) return false;
        }
        if (!first[lanes]) first[lanes]=job+1;''')
    t=once(t,'at(i,products),i%expert_count*k*n/8','at(i,products),(b.compact && i/expert_count>=16 ? 0 : i%expert_count*k*n/8)')
    return once(t,'scratch,t.groups,true))','scratch,t.groups,true,true))')

def stage(src,out):
    files={}
    for name,fn,digest in [
        ('resident.cpp',resident,'43bcbbe614b5049e0aa260a54295af0dc95749a4cfaa878c670ba7d5034ab5ac'),
        ('moe45.cpp',dispatch,'2ef6ec37151aaefea28d78d19c3eec1908aeeabdc8165d0802bc259e147cbefb'),
        ('plan.inc',lambda t:t.replace('218103808ULL','109051904ULL'),'9c8654f225704f2a879924ab2f0aceac0512f7be127ae706bc0c6060f449e2d7'),
        ('moe45.h',str,'ed6df038ec7bb3e588baa54b980745dbae32f3ffde96afcd16163b920ad89e08'),
        ('rows46.h',str,'5ce0d1a51b57eb40d6c949919bb1bbec8841b2d721526867bfcaa5ef842c8e1a')]:
        raw=(src/name).read_bytes()
        if sha256(raw).hexdigest()!=digest: raise ValueError(name)
        files[name]=fn(raw.decode()).encode()
    out.mkdir(exist_ok=False)
    for name,data in files.items(): (out/name).write_bytes(data)
if __name__=='__main__':stage(Path(sys.argv[1]),Path(sys.argv[2]))
