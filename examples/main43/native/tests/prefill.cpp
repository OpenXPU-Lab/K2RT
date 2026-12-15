// SPDX-License-Identifier: Apache-2.0
#include "prefill.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
using namespace main43::prefill;

namespace {
struct State { unsigned calls[2][2]{}; bool partial{}; };
bool prepare(void*, const float*, unsigned rows) { return rows == 5; }
bool check_gu(void*, const float* gu, unsigned rows) {
    for (unsigned r=0; r<rows; ++r)
        for (unsigned s=0; s<slots; ++s)
            if (gu[(r*slots+s)*gu_width] != (r+s)%slots + 16*r) return false;
    return true;
}
template<unsigned M>
bool project(void* context, Phase phase, const Job* job, float* out) {
    if (job->width != M) return false;
    auto& state=*static_cast<State*>(context);
    ++state.calls[unsigned(phase)][M==4];
    unsigned width=phase==Phase::gu ? gu_width : y_width;
    for (unsigned m=0; m<M; ++m)
        std::fill_n(out+width*m, width, float(job->expert+16*job->scatter[m].row));
    if (state.partial && phase==Phase::down) out[0]=std::numeric_limits<float>::quiet_NaN();
    return true;
}
}

int main() {
    State state;
    Backend backend{&state,prepare,check_gu,project<1>,project<4>};
    int32_t ids[40];
    float coeff[40]{},x[5*x_width]{},y[5*y_width]{};
    for (unsigned i=0; i<40; ++i) {
        ids[i]=(i+i/8)%8;
        coeff[i]=float(i%8==0);
    }
    Coverage n{};
    assert(execute(backend,ids,coeff,x,y,5,n)==Status::ok);
    assert(n.m1==8 && n.m4==8);
    for (auto& phase:state.calls) assert(phase[0]==8 && phase[1]==8);
    for (unsigned i=0; i<5*y_width; ++i) assert(y[i]==17*(i/y_width));
    state.partial=true;
    std::fill_n(y,5*y_width,-1);
    assert(execute(backend,ids,coeff,x,y,5,n)==Status::incomplete);
    for (float v:y) assert(v==-1);
    backend.m4=nullptr;
    assert(execute(backend,ids,coeff,x,y,5,n)==Status::unsupported);
    ids[2]=ids[1];
    assert(execute(backend,ids,coeff,x,y,5,n)==Status::invalid);
}
