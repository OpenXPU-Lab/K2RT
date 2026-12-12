// Validation touches only metadata and private command slots. A rejection
// here leaves every initialized output and every live owner unchanged.
void Card::graph(const k2rt_tensor_node_v1 *ops,uint32_t count) {
    REQUIRE(ops && count && count<=K2RT_TENSOR_MAX_NODES,K2RT_INVALID);
    Storage *writes[K2RT_TENSOR_MAX_NODES]{};
    for(unsigned p=0;p<2;p++) if(domains&(1u<<p)) box(p).task.count=0;
    unsigned mask=0;
    for(uint32_t j=0;j<count;j++) {
        const auto& d=ops[j];
        REQUIRE(!d.reserved && std::isfinite(d.alpha) && std::isfinite(d.beta),K2RT_INVALID);
        REQUIRE(d.op>=K2RT_TENSOR_RELU && d.op<=K2RT_TENSOR_BIAS,K2RT_UNSUPPORTED);
        bool mm=d.op==K2RT_TENSOR_MM,linear=d.op==K2RT_TENSOR_LINEAR;
        bool weight=mm || linear || d.op==K2RT_TENSOR_BIAS;
        bool binary=d.op==K2RT_TENSOR_ADD || d.op==K2RT_TENSOR_MUL;
        bool pack=d.op==K2RT_TENSOR_PACK,transpose=d.op==K2RT_TENSOR_TRANSPOSE;
        REQUIRE(bool(d.w)==(binary||weight),K2RT_INVALID);
        auto& yt=get(d.y);
        const auto& y=yt.info;
        REQUIRE(!y.is_view && y.placement!=K2RT_TENSOR_REPLICATE,K2RT_INVALID);
        auto input=[&](ID key,bool strided)->const Info& {
            auto& t=get(key);
            auto *s=t.storage.get();
            REQUIRE(s!=yt.storage.get() && (s->ready || std::find(writes,writes+j,s)!=writes+j),K2RT_INVALID);
            REQUIRE(strided || t.dense(),K2RT_UNSUPPORTED);
            return t.info;
        };
        const auto& x=input(d.x,pack);
        const Info* w=d.w ? &input(d.w,false):nullptr;
        uint64_t m=x.rows,k=x.cols,n=0;
        if(mm || linear) {
            REQUIRE((mm?w->rows:w->cols)==k,K2RT_INVALID);
            n=mm?w->cols:w->rows;
        } else if(binary) {
            REQUIRE(w->rows==m && w->cols==k,K2RT_INVALID);
        } else if(weight) REQUIRE(w->rows==1 && w->cols==k,K2RT_INVALID);
        uint64_t cols=transpose?m:(n?n:(d.op==K2RT_TENSOR_SUM_LAST?1:k));
        REQUIRE(y.rows==(transpose?k:m) && y.cols==cols,K2RT_INVALID);
        if(transpose) REQUIRE(y.placement!=K2RT_TENSOR_ROWS,K2RT_UNSUPPORTED);
        for(unsigned p=0;p<2;p++) if(y.local_rows[p]) {
            auto local=[&](const Info& src,bool entire)->uint64_t {
                uint64_t first=entire ? 0:y.row0[p], rows=entire ? src.rows:y.local_rows[p];
                REQUIRE(src.local_rows[p] && src.row0[p]<=first &&
                        first+rows<=src.row0[p]+src.local_rows[p],K2RT_UNSUPPORTED);
                uint64_t off=src.local_offset[p]+(first-src.row0[p])*src.row_stride;
                return 4*off;
            };
            mask|=1u<<p;
            auto& t=box(p).task;
            auto& node=t.nodes[t.count++];
            node={};
            node.op=d.op; node.m=transpose?m:y.local_rows[p]; node.k=k; node.n=n;
            node.id[0]=x.storage; node.id[2]=y.storage;
            node.offset[0]=local(x,transpose);
            if(w) {
                node.id[1]=w->storage;
                node.offset[1]=local(*w,weight);
            }
            if(pack) { node.rs=x.row_stride; node.cs=x.col_stride; }
            node.alpha=d.alpha; node.beta=d.beta;
            REQUIRE(node.m*k<=INT32_MAX,K2RT_UNSUPPORTED);
        }
        writes[j]=yt.storage.get();
    }
    request(mask,execute);
    for(unsigned i=0;i<count;i++) writes[i]->ready=true;
    ++stats.graphs;
    stats.nodes+=count;
}
