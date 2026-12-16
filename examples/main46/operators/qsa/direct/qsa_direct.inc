// SPDX-License-Identifier: Apache-2.0
inline bool qsa_direct_requested() {
    const auto *v=std::getenv("K2RT46_QSA_DIRECT");
    return v && std::strcmp(v,"1")==0;
}

inline unsigned qsa_direct_rows_limit() {
    const auto *v=std::getenv("K2RT46_QSA_DIRECT_WIDE");
    return v && std::strcmp(v,"1")==0 ? 32 : qsa46::rows;
}

inline unsigned qsa_direct_cells_limit() {
    const auto *v=std::getenv("K2RT46_QSA_DIRECT_CHUNKS");
    return v && std::strcmp(v,"1")==0 ? 128 : qsa46::slots;
}

inline bool qsa_direct_shape(const ggml_tensor *q,const ggml_tensor *k,const ggml_tensor *v,
                            const ggml_tensor *m,const ggml_tensor *s) {
    constexpr auto head_dim=qsa46::dim, query_heads=qsa46::heads, cache_heads=qsa46::kv_heads;
    if (!q || !k || !v || !m || q->type!=GGML_TYPE_F32 || k->type!=GGML_TYPE_F16 ||
        v->type!=GGML_TYPE_F16 || (m->type!=GGML_TYPE_F16 && m->type!=GGML_TYPE_F32) ||
        q->ne[0]!=head_dim || q->ne[1]!=query_heads || q->ne[2]<1 || q->ne[2]>qsa_direct_rows_limit() || q->ne[3]!=1 ||
        k->ne[0]!=head_dim || k->ne[1]!=cache_heads || k->ne[3]!=1 || k->ne[2]<1 || k->ne[2]>262144 ||
        v->ne[1]!=cache_heads || v->ne[3]!=1 || m->ne[1]<q->ne[2] || m->ne[2]!=1 || m->ne[3]!=1)
        return false;
    if (v->nb[1]>v->nb[2] ? v->ne[0]!=k->ne[2] || v->ne[2]!=head_dim : v->ne[2]!=k->ne[2] || v->ne[0]!=head_dim)
        return false;
    if (!s) return m->ne[0]==k->ne[2] && m->ne[1]==q->ne[2];
    if (s->type!=GGML_TYPE_I32 || s->ne[0]!=m->ne[0] || s->ne[1]<1 || s->ne[1]>q->ne[2] ||
        s->ne[2]!=1 || s->ne[3]!=1 || m->ne[1]%s->ne[1]) return false;
    for (unsigned i=0;i<4;++i) if (!s->src[i] || s->src[i]!=m->src[i]) return false;
    const auto group=m->ne[1]/s->ne[1];
    return group>0 && (q->ne[2]+group-1)/group==s->ne[1];
}

inline void run_qsa_direct(ggml_tensor *dst,int ith,int nth,void *userdata) {
    if (ith) return;
    try {
        constexpr auto panel_rows=qsa46::rows, panel_slots=qsa46::slots;
        constexpr auto query_heads=qsa46::heads, head_dim=qsa46::dim;
        static_assert(panel_rows==8 && panel_slots==32,"QSA native panel ABI");
        const auto id=reinterpret_cast<uintptr_t>(userdata);
        require(nth>0 && id>0 && id<=40 && dst,"QSA direct callback");
        const auto *q=dst->src[0], *k=dst->src[1], *v=dst->src[2], *mask_or_top=dst->src[3],
                   *scores=dst->src[4], *blocks=dst->src[5], *tail=dst->src[6];
        require(q && k && v && mask_or_top && (scores ? blocks && tail : !blocks && !tail),"QSA direct sources");
        const auto *mask=scores?nullptr:mask_or_top;
        const auto *top=scores?mask_or_top:nullptr;
        if (mask) require(qsa_direct_shape(q,k,v,mask,nullptr),"QSA direct dense shape");
        const auto live=static_cast<unsigned>(q->ne[2]);
        require(host_contiguous(dst,GGML_TYPE_F32,query_heads*head_dim,live),"QSA direct destination");
        const auto host=[](const ggml_tensor *t) {
            return t && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer);
        };
        require(host(q)&&host(k)&&host(v)&&host(mask_or_top)&&
                (!scores || (host(scores)&&host(blocks)&&host(tail))),"QSA direct residency");
        const auto data=[](const ggml_tensor *t,size_t x,size_t y,size_t z) {
            return static_cast<const unsigned char *>(t->data)+x*t->nb[0]+y*t->nb[1]+z*t->nb[2];
        };
        const auto read=[&](const ggml_tensor *t,size_t x,size_t y,size_t z) {
            if (t->type==GGML_TYPE_F16) {
                ggml_fp16_t value;
                std::memcpy(&value,data(t,x,y,z),sizeof(value));
                return ggml_fp16_to_fp32(value);
            }
            float value;
            std::memcpy(&value,data(t,x,y,z),sizeof(value));
            return value;
        };
        auto read_i=[&](const ggml_tensor *t,size_t x,size_t y){
            int32_t value;
            std::memcpy(&value,data(t,x,y,0),sizeof(value));
            return value;
        };
        if (top) {
            const auto flat=[&](const ggml_tensor *t,ggml_type type,unsigned width,bool by_row) {
                return t->type==type && t->ne[0]>=width && (!by_row || t->ne[1]==live) &&
                       t->ne[2]==1 && t->ne[3]==1;
            };
            require(flat(top,GGML_TYPE_I32,1,true) && flat(scores,GGML_TYPE_F32,1,true) &&
                    flat(blocks,GGML_TYPE_I32,1,false) && flat(tail,GGML_TYPE_I32,1,true) &&
                    blocks->ne[1]==scores->ne[0] && tail->ne[0]+1==blocks->ne[0],
                    "QSA direct rank/pool/tail shapes");
        }
        const auto extent=static_cast<unsigned>(k->ne[2]);
        std::vector<std::vector<unsigned>> visible(live);
        for (unsigned r=0;r<live;++r) {
            auto keep=[&](int32_t key) {
                if (qsa46::cache_cell(key,extent))
                    visible[r].push_back(qsa46::occurrence(static_cast<unsigned>(key),extent,visible[r],qsa_direct_cells_limit()));
            };
            if (mask) {
                for (int64_t c=0;c<mask->ne[0];++c) {
                    const auto bias=read(mask,c,r,0);
                    if (std::isinf(bias)&&bias<0) continue;
                    require(bias==0.0f,"QSA direct mask bias");
                    keep(static_cast<int32_t>(c));
                }
            } else {
                visible[r]=qsa46::ranked(extent,qsa_direct_cells_limit(),top->ne[0],blocks->ne[1],blocks->ne[0],tail->ne[0],
                    [&](auto i){return read_i(top,i,r);},[&](auto p){return read(scores,p,r,0);},
                    [&](auto c,auto p){return read_i(blocks,c,p);},[&](auto c){return read_i(tail,c,r);});
            }
        }
        const bool transposed=v->nb[1]>v->nb[2];
        auto panel=std::make_unique<qsa46::Panel>();
        auto *out=static_cast<float *>(dst->data);
        unsigned panels=0,peak_keys=0;
        for (unsigned first=0;first<live;first+=panel_rows) {
            const auto n=std::min(panel_rows,live-first);
            std::vector<unsigned> keys;
            for (unsigned r=0;r<n;++r) {
                const auto &one=visible[first+r];
                require(!one.empty(),"QSA direct empty visible row");
                keys.insert(keys.end(),one.begin(),one.end());
            }
            std::sort(keys.begin(),keys.end());
            keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
            require(keys.size()<=qsa_direct_cells_limit(),"QSA direct key union");
            peak_keys=std::max(peak_keys,static_cast<unsigned>(keys.size()));
            auto merged=keys.size()>panel_slots?std::make_unique<qsa46::Merge>():nullptr;
            for (size_t at=0;at<keys.size();at+=panel_slots) {
                const auto end=std::min(keys.size(),at+panel_slots);
                const auto low=keys[at],high=keys[end-1];
                std::array<std::vector<unsigned>,panel_rows> cells;
                std::array<bool,panel_rows> active{};
                for (unsigned r=0;r<n;++r) {
                    for (const auto key:visible[first+r]) if (key>=low && key<=high)
                        cells[r].push_back(static_cast<unsigned>(std::lower_bound(keys.begin()+at,keys.begin()+end,key)-(keys.begin()+at)));
                    active[r]=!cells[r].empty();
                    if (!active[r]) cells[r].push_back(0);
                }
                *panel={};
                require(qsa46::pack(*panel,n,static_cast<unsigned>(end-at),cells,
                             [&](auto d,auto h,auto r){
                                 const auto x=read(q,d,h,first+r);
                                 require(std::abs(x)<=0x1p32f,"QSA direct Q range");
                                 return x;
                             },
                             [&](auto d,auto h,auto c){return read(k,d,h,keys[at+c]%extent);},
                             [&](auto d,auto h,auto c){const auto p=keys[at+c]%extent; return transposed?read(v,p,h,d):read(v,d,h,p);}),
                        "QSA direct panel invariant");
                runtime().compute_qsa_direct(*panel);
                ++panels;
                if (merged) for (unsigned r=0;r<n;++r) if (active[r]) merged->add(*panel,r);
            }
            for (unsigned r=0;r<n;++r)
                for (unsigned h=0;h<query_heads;++h) {
                    auto *dest=out+((first+r)*query_heads+h)*head_dim;
                    const auto at=h*panel_rows+r;
                    if (!merged) {
                        std::copy_n(panel->y.data()+at*head_dim,head_dim,dest);
                    } else {
                        require(merged->mass[at]>0,"QSA partition mass");
                        for (unsigned d=0;d<head_dim;++d) {
                            dest[d]=static_cast<float>(merged->total[at*head_dim+d]/merged->mass[at]);
                            require(std::isfinite(dest[d]),"QSA partition result");
                        }
                    }
                }
        }
        const auto commands=3*panels;
        if (qsa_direct_cells_limit()>panel_slots || qsa_direct_rows_limit()>panel_rows)
            std::fprintf(stderr,"K46 qsa_direct_multi layer=%zu rows=%u physical_keys=%lld visible_peak=%u panels=%u launches=%u waits=%u\n",
                         static_cast<size_t>(id-1),live,static_cast<long long>(k->ne[2]),peak_keys,panels,commands,commands);
        else
            std::fprintf(stderr,"K46 qsa_direct layer=%zu rows=%u physical_keys=%lld launches=%u waits=%u\n",
                         static_cast<size_t>(id-1),live,static_cast<long long>(k->ne[2]),commands,commands);
    } catch (const std::exception &e) {
        auto rc=runtime().finish();
        GGML_ABORT("K2RT46 QSA direct close=%d %s",rc,e.what());
    }
}
