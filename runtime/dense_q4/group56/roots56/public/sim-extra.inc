    // Row, branch, adoption and application of nonzero scratch offsets.
    for(int m:{1,128,512})for(int route:{0,1,2,3,4}){
        Fixture f(6144,m);auto& g=f.c.common;
        Type root;root.scratch=&g;
        Buffer in{&root,f.b.base,f.b.size,{1,10}};
        Buffer out{&root,f.b.base,f.b.size,{1,20}};
        f.x.buffer=&in;f.x.data=(void*)0x10000040;
        f.t[0].buffer=&out;f.t[1].buffer=&out;
        g.scratch.capacity=1u<<29;
        f.b.model_weights=true;
        for(int j=0;j<2;++j){
            f.parts[j].model_owner=&f.b;
            Model::objects[j+1]=&f.weights[j];
            f.parts[j].common_weight[0].model.id=j+1;
        }
        if(route==1)f.t[0].data=(void*)0x10000040;
        if(route==2)f.t[1].data=f.t[0].data;
        if(route==3)Model::objects[1]=nullptr;
        if(route==4)g.group_mode=0;
        ActivationGraphScope scope(&f.c,&f.graph);int i=0;
        bool ok=false;
        try{ok=f.step(i);assert(route!=3);}
        catch(const std::runtime_error&){assert(route==3);}
        const bool duo=m==1&&route==0;
        assert(ok==(route==0||route==2));
        assert(g.group_attempts==(route!=4)&&g.group_misses==(route==1));
        assert(g.group_models==size_t(ok+duo)&&g.group_rx==ok&&g.group_ry==g.group_models);
        assert(g.duo_gu==duo&&!g.duo_kv&&g.captures[m>1]==(ok&&!duo));
        assert(log56.size()==size_t(ok)&&i==duo);
    }
    puts("PASS root offsets, mixed routing/disabled and model owner: 15 cases");
