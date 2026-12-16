# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

def adapt(t):
    def sub(a,b):
        nonlocal t
        if t.count(a)!=1: raise ValueError(a)
        t=t.replace(a,b)
    sub('repair, wrong_scale };','repair, wrong_scale, lost_bind, bad_bytes, alias };')
    key='extern "C" k2rt_status k2rt_v04_report_state'
    sub(key,'''static k2rt_status bind_mock(k2rt_v04_session* s,uint32_t pd,const k2rt_v04_image*,
                             const void* payload,size_t bytes,uint64_t* kernel,bool sd){
    using F=k2rt_v04_session::Fault;
    s->check_thread();
    auto &r=s->report;
    assert(!r.pending_mask && pd==s->pd && payload && kernel && !*kernel);
    const auto j=r.bindings;
    const unsigned sizes[]={2304,6848,9088};
    assert(j<3 && bytes==sizes[j] && sd==(j==0));
    if(j==1 && s->fault==F::lost_bind) return K2RT_INVALID;
    ++r.allocations; ++r.bindings;
    r.code_h2d_bytes+=bytes;
    r.code_d2h_bytes+=bytes-(s->fault==F::bad_bytes && j==1);
    *kernel=(s->fault==F::alias && j==1)?17:17+j;
    return K2RT_OK;
}
extern "C" k2rt_status k2rt_v04_bind(k2rt_v04_session* s,uint32_t pd,const k2rt_v04_image* m,
    const void* p,size_t n,uint64_t* h){return bind_mock(s,pd,m,p,n,h,false);}
extern "C" k2rt_status k2rt_v04_bind_sd(k2rt_v04_session* s,uint32_t pd,const k2rt_v04_image* m,
    const void* p,size_t n,uint64_t* h){return bind_mock(s,pd,m,p,n,h,true);}
'''+key)
    sub('    owner.layout46(pd,off,extra);','''    for(unsigned i=0;i<3;++i) owner.lazy_bytes[i].resize(owner.row_images[i+9].bytes);
    owner.layout46(pd,off,extra);
    assert(owner.pools[plan::workspace[pd]].size==109051904);
    assert(owner.rows_plan[pd].work_start==53452288 && owner.rows_plan[pd].wide_start==62664192);''')
    sub('        uint64_t launches=0, gathers=0;', '''        const bool wide=std::any_of(batches.begin(),batches.end(),[](auto b){return b.groups32>0;});
        assert(device.report.bindings==(wide?3u:0u));
        assert(device.report.code_h2d_bytes==(wide?18240u:0u));
        assert(device.report.code_d2h_bytes==device.report.code_h2d_bytes);
        assert(!owner.rows_plan[1-pd].handles[16]);
        uint64_t launches=0, gathers=0;''')
    sub('        if(fault==Fault::second_batch)', '''        if(fault==Fault::lost_bind || fault==Fault::alias || fault==Fault::bad_bytes)
            assert(!device.report.launches && !device.report.waits);
        else if(fault==Fault::second_batch)''')
    sub('    exercise(32,1,repeat,{{32,0,0,0,8}},Fault::repair);','''    for(auto fail:{Fault::lost_bind,Fault::alias,Fault::bad_bytes})
        exercise(32,1,repeat,{{32,0,0,0,8}},fail);
    exercise(32,1,repeat,{{32,0,0,0,8}},Fault::repair);''')
    return t

if __name__=='__main__':
    src,dst=map(Path,sys.argv[1:])
    dst.write_bytes(adapt(src.read_text()).encode())
