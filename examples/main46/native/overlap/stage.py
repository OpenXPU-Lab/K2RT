# SPDX-License-Identifier: Apache-2.0
"""Generate a self-contained incremental source tree before MAIN46 integrate.py."""
from pathlib import Path
from hashlib import sha256
import sys

here = Path(__file__).resolve().parent
pins = {
    'resident.cpp': '79c3ddb37d16fccebbd16e8d57631f35c348afd22be59247b4e116cdd9f639e8',
    'moe45.cpp': 'ec24b8506f614f9ee8dbb8109d3d868b97afbc96d5a89ffbaa4e24142273b050',
    'moe45.h': '60f08b150f251e3f58a8ccde1231422c905d3633f11ec7b5a9bbc2b18bcf26e1',
    'plan.inc': '108acb3b27b294ae886b71c88aee464412ebdc84d30b42ff726ad4e8f87a813d',
    'rows46.h': '5ce0d1a51b57eb40d6c949919bb1bbec8841b2d721526867bfcaa5ef842c8e1a',
}

def once(t, a, b):
    if t.count(a) != 1:
        raise ValueError(a)
    return t.replace(a,b)

def dispatcher(t):
    t = once(t, '#include <limits>', '#include <limits>\n#include <stdexcept>')
    t = once(t, 'const uint64_t* handles, const Batch& b,',
        'const Commands& commands, size_t total_commands, moe52::Window* window, const Batch& b,')
    t = once(t, '    Commands commands;\n    const auto total_commands = build(b,handles,commands);\n', '')
    t = once(t, '            const auto& cmd = commands[next++];', '''            const auto& cmd = commands[next++];
            const bool trace=K2RT52_TRACE && window && phase==Phase::gu_project;
            const auto enter=trace ? moe52::now() : 0;''')
    t = once(t, '''            if (report.native_status) return false;
        }
        report.native_status = k2rt_v04_wait(session, pd);''', '''            if (report.native_status) return false;
            if (trace) window->calls[window->used++]={enter,moe52::now()};
            if (window && phase==Phase::gu_project && j==0) {
                if (trace) window->issued=window->calls[0].second;
                if (window->kick) window->kick(window->worker);
            }
        }
        if (K2RT52_TRACE && window && phase==Phase::gu_project) window->submitted=moe52::now();
        report.native_status = k2rt_v04_wait(session, pd);
        if (K2RT52_TRACE && window && phase==Phase::gu_project) window->completed=moe52::now();''')
    anchor='int32_t k2rt_moe45_run('
    sign=t[t.index(anchor):t.index('    const auto started = Clock::now();',t.index(anchor))]
    t = once(t, sign, '''namespace moe52 {
struct Prepared {
    main41::Batch batch;
    main41::Commands commands;
    size_t count;
};
void Dispose::operator()(Prepared* p) const noexcept { delete p; }
size_t bytes() noexcept { return sizeof(Prepared); }
void compile(Ticket& t,const uint64_t* handles,const Moe45View* views,const Moe45View* experts,
             const uint32_t* ids,const Moe45View* scratch) {
    if(!t.plan) t.plan.reset(new Prepared);
    auto& p=*t.plan;
    p.batch={};
    p.batch.rows=t.rows;
    if(!t.rows || t.rows>16 || t.groups>32 ||
       !main41::prepare(p.batch,handles,views,experts,ids,scratch,t.groups,true))
        throw std::runtime_error("MOE52 plan");
    p.count=main41::build(p.batch,handles,p.commands);
}
static int execute_checked(k2rt_v04_session* session,uint32_t pd,const Prepared& prepared,
            const float* x,const float* coeff,float* y,Moe45Result* out,Window* window) noexcept {
    const auto& batch=prepared.batch;
    const auto rows=batch.rows;
''')
    t=t[:t.index('    main41::Batch batch{};')]+t[t.index('    k2rt_v04_report before{};', t.index('    main41::Batch batch{};')):]
    t=once(t,'main41::execute(session,pd,handles,batch,','main41::execute(session,pd,prepared.commands,prepared.count,window,batch,')
    t+='''
int run(k2rt_v04_session* session,uint32_t pd,uint32_t layer,const Ticket& t,
        const float* x,const float* coeff,float* y,Moe45Result* out,Window* w) noexcept {
    if(!session || pd>=K2RT_V04_PDS || layer==UINT32_MAX || !t.plan ||
       !x || !coeff || !y || !out || std::fegetround()!=FE_TONEAREST) return K2RT_MOE45_INVALID;
    return execute_checked(session,pd,*t.plan,x,coeff,y,out,w);
}
} // namespace moe52

'''+sign+'''    if (!out) return K2RT_MOE45_INVALID;
    *out = {};
    out->dispatch_status = -1;
    const auto start=Clock::now();
    moe52::Prepared local;
    local.batch={};
    local.batch.rows=rows;
    if (!session || pd>=K2RT_V04_PDS || layer==UINT32_MAX || arm>K2RT_MOE45_B ||
        !rows || rows>main41::max_rows || capacity>main41::max_jobs || (capacity && !scratch) ||
        !handles || !views || !experts || !ids || !x || !coeff || !y || std::fegetround()!=FE_TONEAREST ||
        !main41::prepare(local.batch,handles,views,experts,ids,scratch,capacity,arm==K2RT_MOE45_B))
        return K2RT_MOE45_INVALID;
    local.count=main41::build(local.batch,handles,local.commands);
    int rc=moe52::execute_checked(session,pd,local,x,coeff,y,out,nullptr);
    out->abi_elapsed_ns=main41::elapsed(start);
    return rc;
}
'''
    return t

def resident(t):
    t=once(t,'    struct RowPlan {',(here/'worker.inc').read_text()+'\n    struct RowPlan {')
    loop='        for(size_t first=0;first<rows;first+=16){'
    start=t.index(loop)
    stop=t.index('            const uint64_t launches=36*n',start)
    prepare=t[t.index('            const unsigned n=', start):t.index('            Moe45Result r{};',start)]
    prepare=prepare.replace('as_row(view(pd,','as_row(checked(pd,')
    t=t[:start]+(here/'pipeline.inc').read_text().replace('            // PLAN_BODY\n',prepare)+t[stop:]
    return once(t,'            counts[pd]+=n;\n        }\n        std::copy(result', '''            counts[pd]+=n;
            if(more){
                if(K2RT52_OVERLAP) lease.done.get();
                else make(next,first+16);
                trace52(layer,pd,current,next,window);
            }
        }
        std::copy(result''')

def stage(src,out):
    files={}
    for name,digest in pins.items():
        data=(src/name).read_bytes().replace(b'\r\n',b'\n')
        if sha256(data).hexdigest()!=digest:
            raise ValueError('MOE51 source mismatch '+name)
        files[name]=data.decode()
    files['moe45.h']+='\n'+(here/'ticket.h').read_text()
    files['moe45.cpp']=dispatcher(files['moe45.cpp'])
    files['resident.cpp']=resident(files['resident.cpp'])
    out.mkdir()
    for name,t in files.items():
        (out/name).write_bytes(t.encode())
        print(name,sha256(t.encode()).hexdigest())
if __name__=='__main__':
    stage(*map(Path,sys.argv[1:]))
