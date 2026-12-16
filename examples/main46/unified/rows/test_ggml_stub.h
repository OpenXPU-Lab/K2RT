/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace k2rt_main41 {
struct Config {std::string library="mock";};
inline Config config(){return {};}
inline void require(bool gate,const char *msg){if(!gate)throw std::runtime_error(msg);}
inline unsigned calls=0, seen_layer=0,seen_role=0,seen_rows=0;
struct Runtime {
    void hc_shared_rows(unsigned layer,unsigned role,unsigned rows,const float *x,float *y) {
        ++calls;
        seen_layer=layer;seen_role=role;seen_rows=rows;
        for(unsigned r=0;r<rows;++r) {
            std::fill_n(y+r*2048,2048,x[r*(role==2?2048:8192)]+10);
            if(role!=2) {
                std::fill_n(y+rows*2048+r*64,4,x[r*8192]+100);
                std::fill_n(y+rows*2048+r*64+4,60,0);
            }
        }
    }
    void hc_shared(unsigned layer,unsigned role,const float *x,float *y) {
        ++calls;
        seen_layer=layer;seen_role=role;seen_rows=1;
        std::fill_n(y,2048,*x+10);
        if(role!=2) {
            std::fill_n(y+2048,4,*x+100);
            std::fill_n(y+2052,12,0);
        }
    }
    int finish(){return 0;}
};
inline Runtime runtime(){return {};}
}
