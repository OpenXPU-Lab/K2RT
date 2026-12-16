    // One lazily created CPU worker per resident owner. It only sees immutable
    // route metadata, not Native17, the stream, X/H data or device memory.
    struct CpuWorker {
        std::mutex mu;
        std::condition_variable cv;
        bool quit=false, armed=false;
        std::packaged_task<void()> job;
        std::thread thread;
        CpuWorker():thread([this]{
            std::unique_lock<std::mutex> lock(mu);
            for(;;){
                cv.wait(lock,[&]{ return quit || armed; });
                if(quit) return;
                armed=false;
                std::packaged_task<void()> current(std::move(job));
                lock.unlock();
                current();
                current={};
                lock.lock();
            }
        }){}
        ~CpuWorker(){
            {std::lock_guard<std::mutex> lock(mu);quit=true;}
            cv.notify_one();
            thread.join();
        }
        static void start(void* ptr) noexcept {
            auto& cpu=*static_cast<CpuWorker*>(ptr);
            { std::lock_guard<std::mutex> lock(cpu.mu);cpu.armed=true; }
            cpu.cv.notify_one();
        }
        // A task is installed before dispatch but only starts after successful
        // enqueue. Drain/abort also covers preflight and first-launch failures.
        struct Lease {
            CpuWorker* cpu=nullptr;
            std::future<void> done;
            void arm(CpuWorker& target, std::packaged_task<void()> task, moe52::Window& w){
                done=task.get_future();
                std::lock_guard<std::mutex> lock(target.mu);
                target.job=std::move(task);
                cpu=&target;
                w.worker=cpu;
                w.kick=&CpuWorker::start;
            }
            void settle() noexcept {
                if(!cpu) return;
                {
                    std::lock_guard<std::mutex> lock(cpu->mu);
                    if(!cpu->armed && cpu->job.valid()) cpu->job={};
                }
                done.wait();
                cpu=nullptr;
            }
            ~Lease(){settle();}
        };
    };
    std::unique_ptr<CpuWorker> cpu52;
    static void trace52(unsigned layer,unsigned pd,const moe52::Ticket& t,
                        const moe52::Ticket& next,const moe52::Window& w){
        if(!K2RT52_TRACE) return;
        uint64_t ns=0;
        unsigned hits=0;
        for(unsigned j=0;j<w.used;j++){
            auto start=std::max(next.begin,w.calls[j].first);
            auto end=std::min(next.end,w.calls[j].second);
            if(end>start){ns+=end-start; ++hits;}
        }
        flockfile(stderr);
        std::fprintf(stderr,"K52 prep layer=%u pd=%u overlap=%u first=%zu next=%zu rows=%u "
            "bytes=%zu issued=%llu submitted=%llu completed=%llu begin=%llu end=%llu "
            "launches=%u intersections=%u intersection_ns=%llu spans=",
            layer,pd,unsigned(K2RT52_OVERLAP),t.first,next.first,next.rows,
            moe52::bytes(),U(w.issued),U(w.submitted),U(w.completed),U(next.begin),U(next.end),
            w.used,hits,U(ns));
        for(unsigned j=0;j<w.used;j++)
            std::fprintf(stderr,"%s%llu,%llu",j?";":"",U(w.calls[j].first),U(w.calls[j].second));
        std::fputc('\n',stderr);
        funlockfile(stderr);
    }
