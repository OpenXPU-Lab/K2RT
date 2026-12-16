// SPDX-License-Identifier: Apache-2.0
uint64_t qsa_slot_=0,qsa_graph_=0,qsa_calls_=0;

void qsa_alloc() {
    const char *value=std::getenv("K2RT46_QSA_VERIFY");
    if (!value || std::strcmp(value,"1")) return;
    rc(k2rt_v04_alloc(s,0,sizeof(qsa46::Panel),&qsa_slot_),"QSA allocation");
    uint64_t base=0;
    rc(k2rt_v04_probe_aperture(s,0,qsa_slot_,sizeof(qsa46::Panel),&base),"QSA aperture");
    check(qsa_slot_ && base && !(base%256) && base<=(1ULL<<36)-sizeof(qsa46::Panel) &&
          (base&0xffffffffULL)+sizeof(qsa46::Panel)<=(1ULL<<32),"QSA allocation extent");
    for (const auto &p:pools) if (p.pd==0)
        check(p.id!=qsa_slot_ && (p.base+p.size<=base || base+sizeof(qsa46::Panel)<=p.base),"QSA owner alias");
}

void qsa_bind() {
    if (!qsa_slot_) return;
    constexpr plan::Image matmul{
        "qsa/matmul.bin","_Z23kunlun_attention_matmulPhPKhS1_PK21KunlunAttentionConfig",
        "90e315a998c3b4addd3af1af0449a796b03370fb6268e03255547c2d209769d9",2624,16,4,{1,1,1,1}};
    constexpr plan::Image softmax{
        "qsa/softmax.bin","_Z29kunlun_attention_softmax_fastPhPKhS1_PK21KunlunAttentionConfig",
        "c25a79a9644f10a51ea768b7fc200d4b9cbbf25e146716e9a80f10814c604176",4160,16,4,{1,1,1,1}};
    const uint64_t mm=bind_image(0,matmul,false), sm=bind_image(0,softmax,false);
    check(mm!=sm,"QSA images alias");
    using P=qsa46::Panel;
    k2rt_v04_graph_command cmd[6]{};
    auto launch=[&](unsigned j,uint64_t handle,std::array<size_t,4> offsets,std::array<size_t,4> bytes) {
        cmd[j].kind=K2RT_V04_GRAPH_LAUNCH;
        cmd[j].id=handle;
        cmd[j].arg_count=4;
        for (unsigned i=0;i<4;++i)
            cmd[j].args[i]={qsa_slot_,offsets[i],bytes[i],K2RT_V04_PTR,0};
        cmd[j+1].kind=K2RT_V04_GRAPH_WAIT;
    };
    launch(0,mm,{offsetof(P,scores),offsetof(P,k),offsetof(P,q),offsetof(P,qk)},
                {sizeof(P::scores),sizeof(P::k),sizeof(P::q),sizeof(P::qk)});
    launch(2,sm,{offsetof(P,prob),offsetof(P,scores),offsetof(P,mask),offsetof(P,sm)},
                {sizeof(P::prob),sizeof(P::scores),sizeof(P::mask),sizeof(P::sm)});
    launch(4,mm,{offsetof(P,y),offsetof(P,v),offsetof(P,prob),offsetof(P,pv)},
                {sizeof(P::y),sizeof(P::v),sizeof(P::prob),sizeof(P::pv)});
    size_t failed=SIZE_MAX;
    rc(k2rt_v04_graph_prepare(s,cmd,6,&qsa_graph_,&failed),"QSA prepare");
    check(qsa_graph_ && failed==SIZE_MAX,"QSA prepared handle");
}

int qsa_run(qsa46::Panel *p) {
    check(p && ready && qsa_graph_ && qsa_slot_,"QSA owner");
    p->y.fill(std::numeric_limits<float>::quiet_NaN());
    p->scores.fill(std::numeric_limits<float>::quiet_NaN());
    using P=qsa46::Panel;
    constexpr auto prefix=offsetof(P,scores);
    constexpr auto received=sizeof(P::y)+sizeof(P::scores), sent=prefix+received;
    k2rt_v04_report before{}, after{};
    rc(k2rt_v04_report_state(s,&before),"QSA initial state");
    check(idle(before,3),"QSA initial receipt");
    rc(k2rt_v04_upload(s,0,qsa_slot_,0,p,prefix),"QSA inputs");
    rc(k2rt_v04_upload(s,0,qsa_slot_,offsetof(P,y),p->y.data(),sizeof(P::y)),"QSA poison");
    rc(k2rt_v04_upload(s,0,qsa_slot_,offsetof(P,scores),p->scores.data(),sizeof(P::scores)),"QSA score poison");
    size_t failed=SIZE_MAX;
    rc(k2rt_v04_graph_execute(s,qsa_graph_,&failed),"QSA execute");
    check(failed==SIZE_MAX,"QSA execution receipt");
    rc(k2rt_v04_download(s,0,qsa_slot_,offsetof(P,y),p->y.data(),sizeof(P::y)),"QSA Y");
    rc(k2rt_v04_download(s,0,qsa_slot_,offsetof(P,scores),p->scores.data(),sizeof(P::scores)),"QSA scores");
    rc(k2rt_v04_report_state(s,&after),"QSA final state");
    check(idle(after,3) && after.launches-before.launches==3 &&
          after.launch_attempts-before.launch_attempts==3 && after.waits-before.waits==3 &&
          after.h2d_bytes-before.h2d_bytes==sent && after.d2h_bytes-before.d2h_bytes==received &&
          after.allocations==before.allocations && after.releases==before.releases &&
          after.bindings==before.bindings && after.copy_bytes==before.copy_bytes &&
          after.code_h2d_bytes==before.code_h2d_bytes && after.code_d2h_bytes==before.code_d2h_bytes,
          "QSA owner counters");
    check(std::all_of(p->y.begin(),p->y.end(),[](float x){return std::isfinite(x);}),"QSA finite Y");
    check(std::all_of(p->scores.begin(),p->scores.end(),[](float x){return std::isfinite(x);}),"QSA finite scores");
    expected_launches+=3;
    expected_waits+=3;
    expected_h2d+=sent;
    expected_d2h+=received;
    hot_h2d[0]+=sent;
    hot_d2h[0]+=received;
    ++qsa_calls_;
    return 0;
}
