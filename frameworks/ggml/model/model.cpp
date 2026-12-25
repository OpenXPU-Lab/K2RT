// SPDX-License-Identifier: Apache-2.0
// One GGUF mapping, one owner and one execution mode per process.
#if defined(K2RT_CORPUS) && (K2RT_CORPUS != 1 || !defined(K2RT_ACCEPT78) || !defined(K2RT_WIDE_SHORT) || defined(K2RT_WIDE_LONG) || defined(K2RT_HOT_TEACHER))
#error "Corpus requires a separate guarded short build"
#endif
#include "session.hpp"
#ifdef K2RT_HOT_TEACHER
#if K2RT_HOT_TEACHER != 1 || !defined(K2RT_ACCEPT78) || !defined(K2RT_WIDE_SHORT) || defined(K2RT_WIDE_LONG)
#error "Resident teacher measurement requires the isolated guarded short build"
#endif
#include "measure.hpp"
#else
#include "teacher.hpp"
#include "generation.hpp"
#include "prefill.hpp"

int main(int argc,char **argv) try {
    require(argc>1,"k2rt-model graph|generate|feedback|full|wide [OPTIONS]");
    const auto *slash=std::strrchr(argv[0],'/');
    std::string mode=slash?slash+1:argv[0];
    if(mode=="k2rt-model"){
        --argc;
        ++argv;
        mode=argv[0];
    }
    // A wide-capable runtime is a separate build identity. Never run a
    // legacy receipt dialect against that library by accident.
#ifdef K2RT_CORPUS
    if(argc==1 && mode=="--capabilities"){
        std::puts("corpus512");
        return 0;
    }
    require(mode=="corpus","corpus only");
    return gguf_frontend::wide(argc,argv);
#else
#ifndef K2RT_ACCEPT78
    const bool query=
#ifdef K2RT_WIDE_LONG
        argc==1 && mode=="--capabilities";
#else
        false;
#endif
    const std::string option=argc>=2?argv[1]:"";
    require(query || option=="--plan" || option=="--plan512" || option=="--plan-trace512" ||
            option=="--plan-feedback" || option=="--plan-full" || option=="--plan-wide",
            "device execution requires an admission header");
#endif
#ifdef K2RT_WIDE_SHORT
    if(mode=="graph" || mode=="graph73" || mode=="trace512" || mode=="graph512")
        return gguf_frontend::run(argc,argv);
    if(mode=="generate" || mode=="generate73")return gguf_frontend::generate(argc,argv);
    if(mode=="feedback" || mode=="feedback73")return gguf_frontend::feedback(argc,argv);
    if(mode=="full" || mode=="full75"){
        require(argc>=2 && (!std::strcmp(argv[1],"--full") || !std::strcmp(argv[1],"--plan-full")),
                "full mode");
        return gguf_frontend::wide(argc,argv);
    }
#elif defined(K2RT_WIDE_LONG)
    if(argc==1 && mode=="--capabilities"){
        std::puts("wide1024 wide768");
        return 0;
    }
#endif
    require((mode=="wide" || mode=="wide76") && argc>=2 &&
            (!std::strcmp(argv[1],"--wide") || !std::strcmp(argv[1],"--plan-wide")),"mode or edition");
    return gguf_frontend::wide(argc,argv);
#endif
} catch(const std::exception &e){
    std::fprintf(stderr,"k2rt-model rejected %s\n",e.what());
    return 2;
} catch(...){return 3;}
#endif
