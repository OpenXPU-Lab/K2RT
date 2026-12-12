// Compiled after the Q8 arithmetic helpers from attention.xpu. The output
// is read/write scratch until the launch completes, never a published tensor.
extern "C" __global__ __attribute__((aligned(4))) void k2rt_paged_q8_query_tile(
        _global_ptr_ const unsigned *request, _global_ptr_ const unsigned *arena,
        _global_ptr_ float *output) {
    const unsigned cl=cluster_id(),core=core_id();
    if(cl>=4 || core>=4 || core_num()!=16) return;
    const unsigned worker=4*cl+core;
    __local__ __attribute__((aligned(64))) unsigned header[16],map[16],q[4][144],kv[144];
    __local__ __attribute__((aligned(64))) float part[8][256],previous[256];
    GM2LM(request,header,64);
    const unsigned start=header[0],tokens=header[1],groups=header[2],pairs=header[3];
    const unsigned page=header[4],slots=header[5];
    if(start>=200192 || !tokens || tokens>128 || tokens>200192-start ||
       !groups || groups>4 || !pairs || pairs>4 || !page || page>256 ||
       !slots || slots>200192 || slots*page>200192 || start+tokens>slots*page) return;
    const unsigned table_words=(slots+15)&~15u;
    const unsigned tasks_per_position=groups*pairs;
    unsigned task=0;
    for(unsigned t=0;t<tokens;t+=4)
    for(unsigned h=0;h<groups;++h)
    for(unsigned a=0;a<pairs;++a,++task) {
        if((task&15)!=worker) continue;
        const unsigned count=(tokens-t<4)?tokens-t:4;
        const unsigned first=t*tasks_per_position+h*pairs+a;
        for(unsigned x=0;x<count;++x)
            GM2LM(request+16+144*(first+x*tasks_per_position),q[x],sizeof(q[0]));
        float peak[8]={0.f},sum[8]={0.f};
        const unsigned end=start+t+count;
        for(unsigned p=0,base=0;base<end;++p,base+=page) {
            if((p&15)==0) GM2LM(arena+(p&~15u),map,64);
            const unsigned slot=map[p&15];
            if(slot>=slots) return;
            const unsigned begin=table_words+144*((slot*groups+h)*page);
            const unsigned len=(end-base<page)?end-base:page;
            float top[8]={0.f},z[8]={0.f};
            for(unsigned b=0;b<2*count;++b)
                for(unsigned i=0;i<256;++i) part[b][i]=0.f;
            for(unsigned r=0;r<len;++r) {
                GM2LM(arena+begin+r*144,kv,sizeof(kv));
                for(unsigned x=0;x<count;++x) {
                    if(base+r>=start+t+x+1) continue;
                    for(unsigned b=0;b<2;++b) {
                        const unsigned j=2*x+b;
                        const unsigned *query=q[x]+b*68;
                        float score=0.f;
                        for(unsigned g=0;g<8;++g) {
                            int dot=0;
                            for(unsigned k=34*g+2;k<34*g+34;++k)
                                dot+=pa_lane(query,k)*pa_lane(kv,k);
                            score+=float(dot)*(pa_scale(query,g)*pa_scale(kv,g));
                        }
                        score*=0.0625f;
                        const float m=(!r || score>top[j])?score:top[j];
                        const float old=r?pa_decay(m-top[j]):0.f;
                        const float weight=pa_decay(m-score);
                        top[j]=m;
                        z[j]=z[j]*old+weight;
                        for(unsigned g=0;g<8;++g) {
                            const float factor=weight*pa_scale(kv+68,g);
                            for(unsigned i=0;i<32;++i) {
                                const unsigned k=g*32+i;
                                part[j][k]=old*part[j][k]+factor*float(pa_lane(kv+68,g*34+2+i));
                            }
                        }
                    }
                }
            }
            for(unsigned x=0;x<count;++x) {
                const unsigned query_end=start+t+x+1;
                if(base>=query_end) continue;
                const bool last=query_end-base<=page;
                for(unsigned b=0;b<2;++b) {
                    const unsigned j=2*x+b;
                    auto dst=output+(first+x*tasks_per_position)*512+b*256;
                    if(p) GM2LM(dst,previous,sizeof(previous));
                    const float m=(!p || top[j]>peak[j])?top[j]:peak[j];
                    const float old=p?pa_decay(m-peak[j]):0.f;
                    const float weight=pa_decay(m-top[j]);
                    peak[j]=m;
                    sum[j]=sum[j]*old+z[j]*weight;
                    for(unsigned i=0;i<256;++i)
                        previous[i]=old*(p?previous[i]:0.f)+weight*part[j][i];
                    if(last) {
                        const float inv=pa_inverse(sum[j]);
                        for(unsigned i=0;i<256;++i) previous[i]*=inv;
                    }
                    LM2GM(previous,dst,sizeof(previous));
                }
            }
        }
    }
}
