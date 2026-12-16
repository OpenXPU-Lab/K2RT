inline void run(Weights *bank,unsigned domains,const float *x,float *y){
    const char *path=std::getenv("K2RT42_Q6_DUALPROOF");
    if (!path || !*path || domains!=2) {
        run_default(bank,domains,x,y);
        return;
    }
    // The controller runs one request at a time. It changes the marker only
    // after the previous nonstreaming response has completed.
    static unsigned request=0,calls=0,sequence=0;
    unsigned marker=0;
    if (FILE *f=std::fopen(path,"r")) {
        const int fields=std::fscanf(f,"%u",&marker);
        std::fclose(f);
        require(fields==1 && (marker>=1 && marker<=4));
    }
    if (!marker) {
        require(request==0);
        run_default(bank,domains,x,y);
        return;
    }
    if (request!=marker) {
        require(marker==request+1 && (request==0 || calls==7));
        request=marker;
        calls=0;
    }
    const auto idx=calls++;
    require(idx<7);
    if (idx==0) {
        run_default(bank,domains,x,y);
        std::fprintf(stderr,"K44 dualproof prefill request=%u\n",request);
        return;
    }
    const auto serial=sequence++;
    const bool split=(serial%4==0 || serial%4==3);
    using Clock=std::chrono::steady_clock;
    const auto epoch=Clock::now();
    const auto ns=[&]{
        return static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now()-epoch).count());
    };
    require(bank && y);input(x);
    for(unsigned i=0;i<2;i++) {
        require(bank[i].s==bank[0].s && bank[i].pd==i && bank[i].rows==bank[0].rows);
        bank[i].put(bank[i].x,x);
    }
    k2rt::kl1::StreamBatch left(bank[0].s),right(bank[0].s);
    std::array<k2rt::kl1::StreamBatch *,2> lane{&left,&right};
    struct Stamps{ unsigned long long sb,sd,wb,wd; };
    std::array<Stamps,2> time{};
    const auto submit=[&](unsigned p) {
        const auto &v=bank[p];
        require(v.rows==N/2);
        time[p].sb=ns();
        call(lane[p]->enqueue_checked(p,v.quant,v.enc.data(),v.enc.size()),"quant");
        call(lane[p]->enqueue_checked(p,v.mat,v.dot.data(),v.dot.size()),"onchip");
        time[p].sd=ns();
    };
    const auto wait=[&](unsigned p) {
        time[p].wb=ns();
        call(lane[p]->complete(),"head wait");
        time[p].wd=ns();
    };
    submit(0);
    if (split) wait(0);
    submit(1);
    if (!split) wait(0);
    wait(1);
    for(unsigned i=0;i<2;i++)bank[i].get(bank[i].dot[0],y+i*bank[i].rows);
    const auto total=ns();
    std::fprintf(stderr,"K44 dualproof seq=%u request=%u decode=%u arm=%c pd0=%llu,%llu,%llu,%llu pd1=%llu,%llu,%llu,%llu total_ns=%llu\n",
                 serial,request,idx,split?'A':'B',time[0].sb,time[0].sd,time[0].wb,time[0].wd,
                 time[1].sb,time[1].sd,time[1].wb,time[1].wd,total);
}

