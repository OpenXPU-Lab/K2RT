// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

static void require(bool ok,const char *reason){
    if(!ok)throw std::runtime_error(reason);
}

namespace gguf_frontend {
[[maybe_unused]] static int run(int,char **){return 11;}
[[maybe_unused]] static int generate(int,char **){return 12;}
[[maybe_unused]] static int feedback(int,char **){return 13;}
static int wide(int,char **){return 14;}
}

#define main cli_main
#include "cli-main.inc"
#undef main

static int invoke(std::string name,std::string mode,std::string flag={}){
    char *args[]={name.data(),mode.data(),flag.data(),nullptr};
    return cli_main(flag.empty()?2:3,args);
}

int main(){
#ifdef K2RT_WIDE_SHORT
    for(auto mode:{"graph","graph73","trace512","graph512"}){
        for(auto flag:{"--plan","--plan512","--plan-trace512"}){
            assert(invoke("k2rt-model",mode,flag)==11);
            assert(invoke(mode,flag)==11);
        }
        for(auto flag:{"--check","--audit","--audit512","--trace512"}){
            assert(invoke("k2rt-model",mode,flag)==2);
            assert(invoke(mode,flag)==2);
        }
    }
    for(auto mode:{"generate","generate73"}){
        assert(invoke("k2rt-model",mode,"--plan")==12);
        assert(invoke(mode,"--plan")==12);
        assert(invoke("k2rt-model",mode,"--decode")==2);
        assert(invoke(mode,"--decode")==2);
    }
    for(auto mode:{"feedback","feedback73"}){
        assert(invoke("k2rt-model",mode,"--plan-feedback")==13);
        assert(invoke(mode,"--plan-feedback")==13);
        assert(invoke("k2rt-model",mode,"--feedback")==2);
        assert(invoke(mode,"--feedback")==2);
    }
    for(auto mode:{"full","full75"}){
        assert(invoke("k2rt-model",mode,"--plan-full")==14);
        assert(invoke(mode,"--plan-full")==14);
        assert(invoke("k2rt-model",mode,"--full")==2);
        assert(invoke(mode,"--full")==2);
    }
#else
    assert(invoke("k2rt-model","--capabilities")==0);
    assert(invoke("k2rt-model","--capabilities","extra")==2);
#endif
    for(auto mode:{"wide","wide76"}){
        assert(invoke("k2rt-model",mode,"--plan-wide")==14);
        assert(invoke(mode,"--plan-wide")==14);
        assert(invoke("k2rt-model",mode,"--wide")==2);
        assert(invoke(mode,"--wide")==2);
        assert(invoke("k2rt-model",mode,"--plan-wide-extra")==2);
    }
}
