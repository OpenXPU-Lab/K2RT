// SPDX-License-Identifier: Apache-2.0
#include "qsa_selector.hpp"
#include <cassert>

int main() {
    std::vector<unsigned> ids;
    for (const auto cell : {7, 20, 7, 255, 256, -1, 20})
        if (qsa46::cache_cell(cell,256))
            ids.push_back(qsa46::occurrence(static_cast<unsigned>(cell),256,ids,32));
    assert((ids==std::vector<unsigned>{7,20,263,255,276}));
    assert(ids[0]%256==ids[2]%256 && ids[1]%256==ids[4]%256);
    bool blocked=false;
    try { qsa46::cache_cell(257,256); } catch (const std::invalid_argument &) { blocked=true; }
    assert(blocked);
    ids.resize(32);
    blocked=false;
    try { qsa46::occurrence(0,256,ids,32); } catch (const std::invalid_argument &) { blocked=true; }
    assert(blocked);
}
