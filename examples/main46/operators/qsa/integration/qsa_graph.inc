// SPDX-License-Identifier: Apache-2.0
inline bool qsa_verify() {
    const auto *v=std::getenv("K2RT46_QSA_VERIFY");
    return enabled() && v && std::strcmp(v,"1")==0;
}

inline void run_qsa_verify(ggml_tensor *dst,int ith,int nth,void *userdata) {
    if (ith) return;
    try {
        const auto id=reinterpret_cast<uintptr_t>(userdata);
        require(id && id<=40 && nth==1 && dst && dst->src[0],"QSA callback");
        const auto *ref=dst->src[0], *q=dst->src[1], *k=dst->src[2], *v=dst->src[3],
                   *mask=dst->src[4], *selection=dst->src[5];
        const auto live=ref->ne[1];
        constexpr auto width=qsa46::heads*qsa46::dim;
        require(host_contiguous(ref,GGML_TYPE_F32,width,live) &&
                host_contiguous(dst,GGML_TYPE_F32,width,live),"QSA host output");
        std::memcpy(dst->data,ref->data,ggml_nbytes(ref));
        auto host=[](const ggml_tensor *t) {
            return t && t->data && (!t->buffer || ggml_backend_buffer_is_host(t->buffer));
        };
        const auto typed=[](const ggml_tensor *t) { return t->type==GGML_TYPE_F16 || t->type==GGML_TYPE_F32; };
        if (live<1 || live>qsa46::rows || !host(q) || !host(k) || !host(v) ||
            !host(mask) || (selection && !host(selection)) || q->type!=GGML_TYPE_F32 ||
            k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 || !typed(mask) || q->ne[0]!=qsa46::dim ||
            q->ne[1]!=qsa46::heads || q->ne[2]!=live || q->ne[3]!=1 ||
            k->ne[0]!=qsa46::dim || k->ne[1]!=qsa46::kv_heads || k->ne[3]!=1 ||
            v->ne[1]!=qsa46::kv_heads || v->ne[3]!=1 || k->ne[2]<1 || k->ne[2]>262144 ||
            mask->ne[1]<live || mask->ne[2]!=1 || mask->ne[3]!=1) return;

        // Cache V is transposed when streaming attention is disabled.
        const bool transposed=v->nb[1]>v->nb[2];
        if ((transposed && (v->ne[0]!=k->ne[2] || v->ne[2]!=qsa46::dim)) ||
            (!transposed && (v->ne[2]!=k->ne[2] || v->ne[0]!=qsa46::dim))) return;
        if ((selection && (selection->type!=GGML_TYPE_I32 || selection->ne[1]!=1 ||
                           selection->ne[0]!=mask->ne[0] || selection->ne[2]!=1 || selection->ne[3]!=1)) ||
            (!selection && mask->ne[0]!=k->ne[2])) return;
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
        std::array<std::vector<unsigned>,qsa46::rows> cells;
        const auto *extra=std::getenv("K2RT46_QSA_CHUNKS");
        const unsigned cap=extra && std::strcmp(extra,"1")==0 ? 128 : qsa46::slots;
        std::vector<unsigned> keys;
        for (int64_t r=0;r<live;++r) {
            for (int64_t c=0;c<mask->ne[0];++c) {
                const float bias=read(mask,c,r,0);
                if (std::isinf(bias) && bias<0) continue;
                if (bias!=0.0f) return;
                int32_t idx=static_cast<int32_t>(c);
                if (selection) std::memcpy(&idx,data(selection,c,0,0),sizeof(idx));
                if (idx<0 || idx>=k->ne[2] || cells[r].size()==cap ||
                    std::find(cells[r].begin(),cells[r].end(),static_cast<unsigned>(idx))!=cells[r].end()) return;
                cells[r].push_back(static_cast<unsigned>(idx));
                if (std::find(keys.begin(),keys.end(),static_cast<unsigned>(idx))==keys.end()) {
                    if (keys.size()==cap) return;
                    keys.push_back(static_cast<unsigned>(idx));
                }
            }
            if (cells[r].empty()) return;
        }
        std::sort(keys.begin(),keys.end());
        auto merged=std::make_unique<qsa46::Merge>();
        auto panel=std::make_unique<qsa46::Panel>();
        unsigned chunks=0;
        for (size_t start=0;start<keys.size();start+=qsa46::slots) {
            const auto first=keys[start], last=keys[std::min(keys.size(),start+qsa46::slots)-1];
            std::array<std::vector<unsigned>,qsa46::rows> subset;
            std::array<bool,qsa46::rows> active{};
            for (unsigned r=0;r<live;++r) {
                for (const auto idx:cells[r]) if (idx>=first && idx<=last) subset[r].push_back(idx);
                active[r]=!subset[r].empty();
                if (!active[r]) subset[r].push_back(first);
            }
            *panel={};
            if (!qsa46::pack(*panel,static_cast<unsigned>(live),static_cast<unsigned>(k->ne[2]),subset,
                    [&](auto d,auto h,auto r){return read(q,d,h,r);},
                    [&](auto d,auto h,auto c){return read(k,d,h,c);},
                    [&](auto d,auto h,auto c){return transposed?read(v,c,h,d):read(v,d,h,c);})) {
                require(!chunks,"QSA malformed later partition");
                return;
            }
            runtime().compute_qsa(*panel);
            for (unsigned r=0;r<live;++r) if (active[r]) merged->add(*panel,r);
            ++chunks;
        }
        const auto *target=static_cast<const float *>(ref->data);
        double sq=0,norm=0;
        for (unsigned r=0;r<live;++r)
            for (unsigned h=0;h<qsa46::heads;++h)
                for (unsigned i=0;i<qsa46::dim;++i) {
                    const auto at=h*qsa46::rows+r;
                    const double actual=merged->total[at*qsa46::dim+i]/merged->mass[at];
                    const double expected=target[(r*qsa46::heads+h)*qsa46::dim+i];
                    const double diff=actual-expected;
                    sq+=diff*diff;
                    norm+=expected*expected;
                }
        const double rel=norm>0?std::sqrt(sq/norm):std::sqrt(sq);
        std::fprintf(stderr,"K46 qsa_check layer=%zu rows=%lld physical_keys=%lld visible_union=%zu chunks=%u rel_l2=%.9g launches=%u waits=%u\n",
                     static_cast<size_t>(id-1),static_cast<long long>(live),static_cast<long long>(k->ne[2]),
                     keys.size(),chunks,rel,3*chunks,3*chunks);
        require(std::isfinite(rel) && rel<=2e-5,"QSA model reference mismatch");
        const auto *output=std::getenv("K2RT46_QSA_OUTPUT");
        if (output && std::strcmp(output,"1")==0) {
            auto *dst_data=static_cast<float *>(dst->data);
            for (unsigned r=0;r<live;++r)
                for (unsigned h=0;h<qsa46::heads;++h) {
                    const auto at=h*qsa46::rows+r;
                    for (unsigned i=0;i<qsa46::dim;++i) {
                        const auto y=(r*qsa46::heads+h)*qsa46::dim+i;
                        dst_data[y]=static_cast<float>(merged->total[at*qsa46::dim+i]/merged->mass[at]);
                    }
                }
            std::fprintf(stderr,"K46 qsa_output layer=%zu rows=%lld\n",
                         static_cast<size_t>(id-1),static_cast<long long>(live));
        }
    } catch (const std::exception &e) {
        auto rc=runtime().finish();
        GGML_ABORT("K2RT46 QSA close=%d %s",rc,e.what());
    }
}
