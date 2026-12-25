// SPDX-License-Identifier: Apache-2.0
void trial(int n,int m,bool root,int fault){
    bool kv=n==256;
    Fixture f(n,m,kv);
    auto& c=f.c;auto& g=c.common;auto& p=g.pp;
    k2rt_dense_q4 ctx;kunlun::CommonQ4Workspace ws;
    g.handle=&ctx;ctx.workspace=&ws;
    p.enabled=fault!=1;
    Type type;type.scratch=&g;
    Buffer scratch{&type,(void*)0x10000000,0x08000000,{3,7}};
    f.b.base=(void*)0x20000000;f.b.size=0x10000000;
    f.b.model_weights=true;
    f.x.buffer=&scratch;f.x.data=(void*)0x10000040;
    if(root){
        ctx.arena=true;g.scratch.capacity=scratch.size;
        ctx.roots.push_back({{0xfffff00,scratch.size+512},scratch.size,true});
    }else{type.scratch=nullptr;scratch.scratch_root={};}
    for(int i=0;i<3;i++){
        f.t[i].buffer=&scratch;
        f.parts[i].model_owner=&f.b;
        Model::objects[i+1]=&f.weights[i];
        f.parts[i].common_weight[0].model.id=i+1;
    }
    {
        ActivationGraphScope scope(&c,&f.graph);
        ScopePP57 pp(g);
        int i=0;
        assert(!k2p_execute(&c,f.t) && f.step(i) && !i && ws.st.calls==1);
        assert(ctx.info.submissions==1 && !ws.act.prepared_matmuls);
        if(kv)activation_write(&c,&f.rope);
        switch(fault){
            case 2:++g.snapshot;break;
            case 3:f.t[1].data=f.x.data;break;
            case 4:c.activation.lease[0].reset();break;
            case 5:ctx.ticket.x.offset+=64;break;
            case 6:++ctx.ticket.generation;break;
            case 7:ctx.ticket.left=0;break;
            case 8:ctx.ticket.lease=0;break;
            case 9:++ctx.ticket.root.owner;break;
            case 10:++ctx.ticket.rows;break;
            case 11:c.activation.lease[0].rows++;break;
            case 12:Model::objects[2]=nullptr;break;
            case 13:ws.failure=1;break;
            case 14:ws.failure=2;break;
            case 15:f.rope.data=f.x.data;activation_write(&c,&f.rope);break;
        }
        bool ok=false,threw=false;
        try{ok=k2p_execute(&c,f.t+1);}
        catch(const std::runtime_error&){threw=true;}
        assert(threw==(fault>=5 && fault<=14));
        if(fault){
            assert(!ok && !p.hits && ctx.info.submissions==1);
            const bool issued=fault==13 || fault==14;
            assert(ws.st.calls==(issued?2u:1u) && bool(ctx.info.failed)==issued);
            if(issued)assert(live(&ctx)==K2RT_BACKEND);
        }else{
            if(!ok)fprintf(stderr,"n=%d m=%d attempt=%zu misses=%zu gen=%zu snap=%zu input=%p use=%d ready=%d rem=%d\n",n,m,
              p.attempts,p.misses,size_t(c.activation.generation),size_t(g.snapshot),(void*)c.activation.input,c.activation.use,
              activation_ready(&c,0,2048,m),int(c.activation.remaining.at(&f.x)));
            assert(ok);
            if(kv)assert(k2p_execute(&c,f.t+2));
            f.retired();
            const size_t hits=kv?2:1;
            assert(p.hits==hits && p.borrowed==hits && p.root_x==hits*root && p.root_y==hits*root &&
                   p.waits==hits && c.activation.hits[0]==hits && !ctx.ticket.left);
            assert(ctx.info.submissions==int(hits)+1 && ws.st.calls==hits+1 && ws.act.prepared_matmuls==hits);
            assert(!k2p_execute(&c,f.t+1) && !p.misses);
            p.finish();
        }
    }
    assert(!ctx.ticket.active && !ctx.ticket.lease && !ctx.ticket.generation);
}
int main(){
    for(bool roots:{false,true})for(int n:{256,5632,6144}){
        for(int m:{2,63,64,65,127,128,129,511,512})trial(n,m,roots,0);
        for(int fail=1;fail<=15;fail++)trial(n,128,roots,fail);
    }
    puts("PP57 graph+native host: 54 admissions, 90 negatives including 12 backend failures");
}
