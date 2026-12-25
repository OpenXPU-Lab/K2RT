// SPDX-License-Identifier: Apache-2.0
struct PP57 {
    bool enabled=false;
    size_t attempts=0,misses=0,hits=0,kv=0,ff=0,root_x=0,root_y=0,borrowed=0,waits=0;
    void setup(int mode){
        const auto* key=std::getenv("K2RT_KL1_PP57");
        if(!key || !std::strcmp(key,"0") || mode!=2)return;
        GGML_ASSERT(!std::strcmp(key,"1"));enabled=true;
    }
    void finish()const{
        if(!enabled)return;
        GGML_ASSERT(attempts==hits+misses && hits==kv+ff && waits==hits &&
                    root_x<=hits && root_y<=hits && borrowed<=hits);
        std::fprintf(stderr,"K2RT_PP57 attempts=%zu misses=%zu hits=%zu kv=%zu ff=%zu "
                     "root_x=%zu root_y=%zu borrowed=%zu waits=%zu\n",
                     attempts,misses,hits,kv,ff,root_x,root_y,borrowed,waits);
    }
};
