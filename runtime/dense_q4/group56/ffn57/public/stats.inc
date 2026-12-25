// SPDX-License-Identifier: Apache-2.0
struct Branch57 {
    size_t mode=0,attempts=0,pattern=0,unsafe=0,candidates=0,misses=0,hits=0;
    size_t roots=0,borrowed=0,reuse=0,submitted=0,completed=0,waits=0,quant=0,generic=0,wave=0,glu=0;
    void setup(int group){
        auto val=std::getenv("K2RT_KL1_FFN57");
        if(!val || !std::strcmp(val,"0") || group!=2)return;
        mode=!std::strcmp(val,"split")?1:!std::strcmp(val,"tail")?2:
             !std::strcmp(val,"split-live")?3:!std::strcmp(val,"tail-live")?4:0;
        GGML_ASSERT(mode);
    }
    void finish()const{
        if(!mode)return;
        GGML_ASSERT(attempts==pattern+unsafe+candidates && candidates==hits+misses &&
          submitted==5*hits && completed==submitted && waits==(mode%2?3:1)*hits &&
          quant==hits*2 && generic==hits && wave==hits && glu==hits &&
          roots<=hits*5 && borrowed<=hits*3 && reuse<=(mode>2?hits:0));
        std::fprintf(stderr,"K2RT_FFN57 mode=%zu attempts=%zu pattern=%zu unsafe=%zu candidates=%zu misses=%zu hits=%zu "
          "roots=%zu borrowed=%zu reuse=%zu submitted=%zu completed=%zu waits=%zu quant=%zu generic=%zu wave=%zu glu=%zu\n",
          mode,attempts,pattern,unsafe,candidates,misses,hits,roots,borrowed,reuse,submitted,completed,waits,quant,generic,wave,glu);
    }
};
