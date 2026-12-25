// SPDX-License-Identifier: Apache-2.0
static void scenario(int n,int mode,int alias,bool reverse,int bad){
    using namespace kunlun;
    Fixture f(n,1);
    auto& g=f.c.common;
    auto& branch=g.branch;
    ggml_tensor h=f.t[0];
    h.op=GGML_OP_GLU;h.src[0]=f.t;h.src[1]=f.t+1;
    auto& y=f.t[2];y.src[1]=&h;y.ne[0]=2048;y.nb[1]=8192;
    f.w[2].ne[0]=n;f.w[2].ne[1]=2048;
    f.graph={f.t+reverse,f.t+!reverse,&h,&y};
    alignas(256) static Byte memory[3][8<<20];
    struct alignas(256) Arena {Byte prefix[256],slots[5][24576],suffix[256];};
    static Arena arena;auto& io=arena.slots;
    alignas(256) Buf scales,quant,identity;
    Activation act;
    act.quant=&quant;act.scale=&scales;
    State state;
    state.activation=&act;state.w8_i32=&identity;
    for(int i:{57,59,64})state.programs[i].index=i;
    CommonQ4Workspace work{&state};
    Vendor vendor;f.c.glu.state.vendor=&vendor;
    k2rt_dense_q4 ctx;g.handle=&ctx;ctx.workspace=&work;
    Type root;root.scratch=&g;
    Buffer buf{&root,io,sizeof io,{8,9}};
    ctx.roots.push_back({{uintptr_t(io)-256,sizeof(io)+512},sizeof(io),true});
    g.scratch.capacity=1<<20;
    f.b.model_weights=true;f.b.base=memory;f.b.size=sizeof memory;
    for(int i=0;i<3;i++){
        auto& w=f.weights[i];
        w={i==2?n:2048,i==2?2048:n,i+1,memory[i]};
        memory[i][0]=i+1;memory[i][w.info().payload_bytes]=2*(i+1);
        f.parts[i].model_owner=&f.b;Model::objects[i+1]=&w;
        f.parts[i].common_weight[0].model.id=i+1;
        f.w[i].data=f.parts[i].ptr[0]=memory[i];
    }
    int slot=0;
    for(auto z:{&f.x,f.t,f.t+1,&h,&y}){
        z->buffer=&buf;z->data=io[slot++];
    }
    memset(io,0,sizeof io);io[0][0]=7;
    if(alias&1)h.data=io[0];
    if(alias&2)y.data=io[reverse+1]+64;
    if(alias==4)y.data=io[0];
    submitted=waits=0;
    branch.mode=mode;
    switch(bad){
        case 1:f.view.src[0]=&h;f.graph.push_back(&f.view);break;
        case 2:f.graph.insert(f.graph.begin()+1,&f.rope);break;
        case 3:f.t[1].flags|=GGML_TENSOR_FLAG_OUTPUT;break;
        case 4:h.flags|=GGML_TENSOR_FLAG_NO_FUSION;break;
        case 5:f.t[0].data=f.x.data;break;
        case 6:y.data=h.data;break;
        case 7:state.programs[64].code=0;break;
        case 8:state.pending=true;break;
        case 9:vendor.stream=&vendor;break;
        case 10:act.valid=true;break;
        case 11:f.c.activation.generation=UINT64_MAX;break;
        case 12:y.data=io[4]+4;break;
        case 13:f.t[1].src[1]=&h;break;
        case 14:f.x.flags|=GGML_TENSOR_FLAG_INPUT;h.data=f.x.data;break;
        case 15:h.data=f.t[0].data;break;
        case 16:f.t[1].src[2]=f.w;break;
        case 17:f.c.activation.enabled=false;break;
        case 18:g.group_mode=1;break;
        case 19:state.w8_i32->length=128;break;
        case 20:buf.scratch_root.id++;break;
        case 21:ctx.roots[0].published=false;break;
        case 22:Model::objects[3]=nullptr;break;
        case 23:f.view.src[0]=&f.x;f.graph.push_back(&f.view);break;
        case 24:f.t[0].flags=0;break;
        case 25:f.c.id=1;break;
        case 26:act.epoch=UINT64_MAX;break;
    }
    ActivationGraphScope scope(&f.c,&f.graph);
    Users57 users(mode,&f.graph);
    int pos=0;
    bool ok=false,rejected=false;
    try{ok=k2f_execute(&f.c,&f.graph,pos,f.graph[0],users);}
    catch(const std::runtime_error& err){
        fprintf(stderr,"rejected n=%d mode=%d alias=%d reverse=%d bad=%d %s\n",
                n,mode,alias,int(reverse),bad,err.what());
        rejected=true;
    }
    assert(rejected==(bad>=20 && bad<=22));
    assert(ok==bool(mode && !bad && (!alias || mode>2)));
    if(!rejected)branch.finish();
    assert(fifo.empty());
    if(!ok){
        assert(!pos && !ctx.info.submissions && !submitted && !waits && !branch.hits &&
               !invalidates && !work.statistics().calls && !f.c.activation.input);
        if(bad==7 || bad==8 || bad==9 || bad==10 || bad==19 || bad==26){
            assert(branch.candidates==1 && branch.misses==1);
            // The untouched GROUP56 consumes X exactly once as a pair.
            g.scratch.capacity=0;
            assert(f.step(pos) && pos==1 && log56.size()==1 && log56[0].op==2);
            f.retired();
        }
        return;
    }
    f.retired();
    assert(f.c.activation.generation==1 && f.c.activation.remaining.at(&h)==0);
    assert(invalidates==4 && f.c.glu_calls==1 && branch.hits==1 && branch.roots==5 &&
           branch.borrowed==3 && pos==3 && branch.reuse==bool(alias));
    assert(ctx.info.submissions==3 && work.statistics().calls==3 && submitted==5 &&
           waits==(mode%2?3:1));
    // Deferred writes must observe X=7, G=10, U=13, H=33, Y=42.
    for(size_t i=0;i<8192;i++)assert(static_cast<Byte*>(y.data)[i]==42);
}
int main(){
    for(int n:{5632,6144})for(bool reverse:{false,true}){
        for(int mode=0;mode<=4;mode++)for(int alias=0;alias<=4;alias++)scenario(n,mode,alias,reverse,0);
        for(int bad=1;bad<=26;bad++)scenario(n,4,0,reverse,bad);
    }
    puts("FFN57 graph/Dense/Common FIFO: 204 cases, 48 hits, 24 cold/busy original GU fallbacks");
}
