#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace k2rt::kv {
inline void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

// Borrowed page spans remain valid until the owner evicts the sequence.
// Length and stride are in bytes. A span starts at KV head 0 of token 0.
struct Span {
    const uint8_t *ptr;
    size_t length, stride;
};
struct Page { Span k, v; };
struct Table {
    size_t page_size, row_bytes, limit;
    std::vector<Page> pages;
    size_t used = 0;

    Table(size_t page_size, size_t row_bytes, size_t limit)
        : page_size(page_size), row_bytes(row_bytes), limit(limit) {
        require(page_size && row_bytes && limit, "empty geometry");
    }
    void append(size_t start, size_t count, const std::vector<Page> &spans) {
        require(count && start == used && count <= limit-used, "nonconsecutive append");
        const size_t first = start/page_size, last = (start+count-1)/page_size;
        require(spans.size() == last-first+1, "wrong page count");
        auto same = [](Span a, Span b){return a.ptr==b.ptr && a.stride==b.stride;};
        for (size_t i=first; i<=last; ++i) {
            auto p = spans[i-first];
            size_t n = std::min(page_size, start+count-i*page_size);
            for (auto s : {p.k,p.v})
                require(s.ptr && s.stride>=row_bytes && s.length>=row_bytes &&
                        n-1 <= (s.length-row_bytes)/s.stride, "short page");
            if (i<pages.size())
                require(same(p.k,pages[i].k) && same(p.v,pages[i].v), "changed prefix");
        }
        pages.resize(last+1);
        std::copy(spans.begin(), spans.end(), pages.begin()+first);
        used += count;
    }
    void truncate(size_t keep) {
        require(keep<=used,"cannot extend prefix");
        pages.resize(keep ? 1+(keep-1)/page_size : 0);
        used = keep;
    }
    template<class Visitor> void visit(size_t end, Visitor &&visit_row) const {
        require(end && end<=used,"attention beyond committed KV");
        for (size_t base=0; base<end;) {
            const auto &p = pages[base/page_size];
            const size_t n = std::min(page_size,end-base);
            for (size_t j=0;j<n;++j)
                visit_row(p.k.ptr+j*p.k.stride,p.v.ptr+j*p.v.stride);
            base += n;
        }
    }
};

// One causal query. No padded slots, page-level normalization or score matrix.
// The provider defines the packed dot product and value conversion.
template<int Width, class Dot, class Unpack>
void attention(const Table &table, size_t end, float scale,
               Dot dot, Unpack unpack, float *out) {
    static_assert(Width>0);
    require(out && std::isfinite(scale) && scale>0,"attention arguments");
    alignas(64) float value[Width];
    std::fill_n(out,Width,0.0f);
    float maximum=-std::numeric_limits<float>::infinity(), denom=0;
    table.visit(end,[&](const uint8_t *k, const uint8_t *v) {
        float score = dot(k)*scale;
        float rescale=1, weight=1;
        if (score>maximum) {
            rescale=std::exp(maximum-score);
            maximum=score;
            for (int i=0;i<Width;++i) out[i]*=rescale;
        } else weight=std::exp(score-maximum);
        unpack(v,value);
        for (int i=0;i<Width;++i) out[i]+=value[i]*weight;
        denom=denom*rescale+weight;
    });
    require(std::isfinite(maximum) && std::isfinite(denom) && denom>0,"bad softmax");
    const float reciprocal=1.0f/denom;
    for (int i=0;i<Width;++i) {
        out[i]*=reciprocal;
        require(std::isfinite(out[i]),"bad attention result");
    }
}
} // namespace k2rt::kv
