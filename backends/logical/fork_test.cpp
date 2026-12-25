/* Run against the already built mock worker only; see fork_test.sh. */
#include "k2rt_card.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
int main() {
    k2rt_card_api_v1 api{};
    k2rt_request req{1,0,0,0,sizeof api};
    uint32_t written=0;
    assert(!k2rt_card_get_api(&req,&api,&written) && written==sizeof api);
    k2rt_card *id=nullptr;
    assert(!api.open(0,&id));
    k2rt_card_options_v1 opt{K2RT_CARD_SPLIT_N,K2RT_CARD_ANY_PD,0,K2RT_CARD_DEVICE,{}};
    std::vector<int8_t> w(256*128,7),x(32*128,-3);
    std::vector<float> y(32*256,0);
    assert(!api.load(id,32,256,128,w.data(),w.size(),&opt));
    assert(!api.prepare_x(id,x.data(),x.size()));
    assert(!api.execute(id));
    auto child=fork();
    assert(child>=0);
    if(!child) {
        assert(api.execute(id)==K2RT_OWNER);
        assert(api.close(&id)==K2RT_OWNER);
        std::exit(0); // intentionally invoke TLS destructors
    }
    int status=0;
    assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==0);
    assert(!api.execute(id));
    assert(!api.read_y(id,y.data(),y.size()*4));
    assert(std::all_of(y.begin(),y.end(),[](float v){return v==-2688;}));
    k2rt_card_receipt_v1 r{};
    assert(!api.receipt(id,&r) && r.plan.count==2 && r.output_ready);
    for(auto& owner:r.owners) assert(owner.launches==2 && !owner.status);
    assert(!api.close(&id) && !id);
    std::puts("PASS fork child full exit, parent owners survive");
}
