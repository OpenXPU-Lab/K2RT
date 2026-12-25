// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wide.hpp"
namespace prefix_model {
constexpr unsigned context=512,chunk=64;
template<class Lookup,class Head,class Sink,class Observer>
void evaluate(stack_model::Driver &d,unsigned tokens,unsigned vocab,Lookup lookup,Head &head,Sink sink,Observer observed){
    stack_model::require(tokens==context,"fixed prefix");
    wide_model::evaluate(d,tokens,chunk,vocab,lookup,head,sink,
        [&](unsigned at,unsigned,const auto &report,unsigned emitted){observed(at,report,emitted);});
}
} // namespace prefix_model
