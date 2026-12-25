#include "w8a8.h"
#include "../matmul_integer.h"
#include "kl1.h"
#include "k2rt_card.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace k2rt::w8a8 {
namespace {
constexpr uint32_t max_inner=INT32_MAX/(128*128);
constexpr uint32_t card_inner=1024;

size_t area(uint32_t rows,uint32_t cols) {
    if (!rows || !cols || uint64_t(rows)*cols>SIZE_MAX/sizeof(int32_t))
        throw std::invalid_argument("W8A8 matrix extent");
    return size_t(rows)*cols;
}

void require_rne() {
    if(std::fegetround()!=FE_TONEAREST)throw std::invalid_argument("W8A8 requires FP32 round to nearest");
}

float bf16_to_float(uint16_t word) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"FP32 format");
    uint32_t bits=uint32_t(word)<<16;
    float value;
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}

uint32_t round_up(uint32_t value,uint32_t step) {
    if(value>UINT32_MAX-(step-1))throw std::invalid_argument("W8A8 padded extent");
    return (value+step-1)/step*step;
}

void validate(const Activations& a,const Weights& w) {
    if(a.inner!=w.inner || a.inner>max_inner || a.values.size()!=area(a.rows,a.inner) ||
       w.values.size()!=area(w.columns,w.inner) || a.scales.size()!=a.rows || w.scales.size()!=w.columns)
        throw std::invalid_argument("W8A8 shape or accumulator range");
    for(uint32_t row=0;row<a.rows;++row) {
        float scale=a.scales[row];
        if(scale<0 || !std::isfinite(scale))throw std::invalid_argument("W8A8 activation scale");
        if(!scale) {
            const auto begin=a.values.begin()+size_t(row)*a.inner;
            if(std::any_of(begin,begin+a.inner,[](int8_t q){return q!=0;}))
                throw std::invalid_argument("W8A8 nonzero row with zero activation scale");
        }
    }
    if(std::any_of(w.scales.begin(),w.scales.end(),[](float s){return !(s>0) || !std::isfinite(s);}))
        throw std::invalid_argument("W8A8 weight scale must be positive and finite");
}

template<typename T,typename Convert>
Activations dynamic(const std::vector<T>& src,uint32_t rows,uint32_t inner,Convert convert) {
    if(src.size()!=area(rows,inner) || inner>max_inner)
        throw std::invalid_argument("W8A8 input extent");
    require_rne();
    Activations a{rows,inner,std::vector<int8_t>(src.size()),std::vector<float>(rows)};
    for(uint32_t row=0;row<rows;++row) {
        size_t begin=size_t(row)*inner;
        float peak=0;
        for(uint32_t k=0;k<inner;++k) {
            float value=convert(src[begin+k]);
            if(!std::isfinite(value))throw std::invalid_argument("W8A8 nonfinite input");
            peak=std::max(peak,std::abs(value));
        }
        if(!peak)continue;
        float inverse=127.0f/peak;
        a.scales[row]=peak/127.0f;
        if(!std::isfinite(inverse) || !a.scales[row])
            throw std::invalid_argument("W8A8 nonzero activation scale underflow");
        for(uint32_t k=0;k<inner;++k) {
            float scaled=std::clamp(convert(src[begin+k])*inverse,-128.0f,127.0f);
            float lower=std::floor(scaled);
            int value=static_cast<int>(lower);
            if(scaled-lower>0.5f || (scaled-lower==0.5f && value%2))++value;
            a.values[begin+k]=static_cast<int8_t>(value);
        }
    }
    return a;
}

void accumulate(std::vector<int32_t>& dst,const std::vector<int32_t>& part,uint32_t width) {
    const auto bound=static_cast<int32_t>(width)*128*128;
    for(size_t i=0;i<dst.size();++i) {
        if(part[i]<-bound || part[i]>bound)throw std::runtime_error("W8A8 invalid integer ABI value");
        dst[i]+=part[i];
    }
}

void run_legacy(const Activations& a,const Weights& w,uint32_t begin,uint32_t length,
                std::vector<int32_t>& sum) {
    const uint32_t end=begin+length;
    for(uint32_t offset=begin;offset<end;) {
        uint32_t width=std::min(64u,end-offset);
        std::vector<int8_t> x(area(a.rows,width)), b(area(width,w.columns));
        for(uint32_t row=0;row<a.rows;++row)
            std::copy_n(a.values.data()+size_t(row)*a.inner+offset,width,x.data()+size_t(row)*width);
        for(uint32_t k=0;k<width;++k)
            for(uint32_t col=0;col<w.columns;++col)
                b[size_t(k)*w.columns+col]=w.values[size_t(col)*w.inner+offset+k];
        std::vector<int32_t> out(sum.size());
        uint32_t completed=0;
        int status=k2rt_matmul_integer(0,a.rows,width,w.columns,K2RT_I8,x.data(),x.size(),0,
                         K2RT_I8,b.data(),b.size(),0,out.data(),out.size()*sizeof(int32_t),&completed);
        if(status) {
            k2rt_state_v1 state{};
            int drain=k2rt_kl1_drain_last(&state);
            throw std::runtime_error("W8A8 integer ABI failed "+std::to_string(status)+
                                     " drain "+std::to_string(drain));
        }
        if(completed!=uint64_t(a.rows)*((uint64_t(w.columns)+31)/32))
            throw std::runtime_error("W8A8 incomplete integer ABI output");
        accumulate(sum,out,width);
        offset+=width;
    }
}

k2rt_card_api_v1 load_card_api() {
    k2rt_card_api_v1 api{};
    const k2rt_request request{1,0,0,0,sizeof(api)};
    uint32_t written=0;
    if(k2rt_card_get_api(&request,&api,&written) || written!=sizeof(api) ||
       api.major!=1 || api.minor || api.bytes!=sizeof(api) || api.reserved ||
       !api.open || !api.load || !api.run || !api.receipt || !api.close)
        throw std::runtime_error("W8A8 incompatible K2RT FC API");
    return api;
}

void run_card(const k2rt_card_api_v1& api,uint32_t m,uint32_t n,uint32_t k,
              const std::vector<int8_t>& x,const std::vector<int8_t>& w,std::vector<float>& y) {
    k2rt_card *card=nullptr;
    int status=api.open(0,&card);
    if(status || !card)throw std::runtime_error("W8A8 FC open "+std::to_string(status));
    k2rt_card_receipt_v1 r{};
    const k2rt_card_options_v1 options{K2RT_CARD_AUTO,K2RT_CARD_ANY_PD,0,K2RT_CARD_COLD,{0,0}};
    status=api.load(card,m,n,k,w.data(),w.size(),&options);
    if(!status)status=api.run(card,x.data(),x.size(),y.data(),y.size()*sizeof(float));
    if(!status)status=api.receipt(card,&r);
    int close=api.close(&card);
    if(status || close || card || r.operation!=K2RT_CARD_RUN || !r.output_ready || !r.sequence ||
       r.plan.ordinal || r.plan.m!=m || r.plan.n!=n || r.plan.k!=k || !r.plan.count || r.plan.count>2)
        throw std::runtime_error("W8A8 FC completion "+std::to_string(status)+" close "+std::to_string(close));
    for(uint32_t i=0;i<r.plan.count;++i)
        if(r.owners[i].status || r.owners[i].sdk || r.owners[i].launches!=1 ||
           r.owners[i].pd!=r.plan.shards[i].pd)
            throw std::runtime_error("W8A8 invalid FC owner receipt");
}
} // namespace

Activations quantize(const std::vector<float>& input,uint32_t rows,uint32_t inner) {
    return dynamic(input,rows,inner,[](float x){return x;});
}

Activations quantize_bf16(const std::vector<uint16_t>& input,uint32_t rows,uint32_t inner) {
    return dynamic(input,rows,inner,bf16_to_float);
}

std::vector<int32_t> dot(const Activations& a,const Weights& w) {
    validate(a,w);
    std::vector<int32_t> sum(area(a.rows,w.columns));
    k2rt_card_api_v1 card{};
    const uint32_t rows=round_up(a.rows,32), cols=round_up(w.columns,128);
    for(uint32_t offset=0;offset<a.inner;) {
        uint32_t width=std::min(card_inner,a.inner-offset), physical=round_up(width,128);
        std::vector<int8_t> x(area(rows,physical)), wt(area(cols,physical));
        for(uint32_t row=0;row<a.rows;++row)
            std::copy_n(a.values.data()+size_t(row)*a.inner+offset,width,x.data()+size_t(row)*physical);
        for(uint32_t col=0;col<w.columns;++col)
            std::copy_n(w.values.data()+size_t(col)*w.inner+offset,width,wt.data()+size_t(col)*physical);
        if(std::find(x.begin(),x.end(),INT8_MIN)!=x.end() || std::find(wt.begin(),wt.end(),INT8_MIN)!=wt.end()){
            run_legacy(a,w,offset,width,sum);
        }else{
            if(!card.open)card=load_card_api();
            std::vector<float> partial(area(rows,cols));
            run_card(card,rows,cols,physical,x,wt,partial);
            const float bound=float(width*127*127);
            for(uint32_t row=0;row<a.rows;++row)
                for(uint32_t col=0;col<w.columns;++col) {
                    float value=partial[size_t(row)*cols+col];
                    if(!(std::abs(value)<=bound) || std::trunc(value)!=value)
                        throw std::runtime_error("W8A8 FC result outside exact FP32 integer range");
                    sum[size_t(row)*w.columns+col]+=static_cast<int32_t>(value);
                }
        }
        offset+=width;
    }
    return sum;
}

std::vector<float> dequantize(const Activations& a,const Weights& w,const std::vector<int32_t>& accum,
                              const std::vector<float>& bias) {
    validate(a,w);
    if(accum.size()!=area(a.rows,w.columns) || (!bias.empty() && bias.size()!=w.columns))
        throw std::invalid_argument("W8A8 output extent");
    if(std::any_of(bias.begin(),bias.end(),[](float b){return !std::isfinite(b);}))
        throw std::invalid_argument("W8A8 nonfinite bias");
    require_rne();
    std::vector<float> output(accum.size());
    for(uint32_t row=0;row<a.rows;++row)
        for(uint32_t col=0;col<w.columns;++col) {
            const size_t i=size_t(row)*w.columns+col;
            if(!a.scales[row] && accum[i])throw std::invalid_argument("W8A8 nonzero zero-scale accumulator");
            const float weighted=float(accum[i])*w.scales[col];
            const float scaled=bias.empty()?weighted*a.scales[row]:std::fma(weighted,a.scales[row],bias[col]);
            if(!std::isfinite(scaled))throw std::invalid_argument("W8A8 nonfinite dequantization");
            output[i]=scaled;
        }
    return output;
}

std::vector<uint16_t> dequantize_bf16(const Activations& a,const Weights& w,
                                     const std::vector<int32_t>& accum,const std::vector<uint16_t>& bias) {
    std::vector<float> expanded(bias.size());
    std::transform(bias.begin(),bias.end(),expanded.begin(),bf16_to_float);
    const auto output=dequantize(a,w,accum,expanded);
    std::vector<uint16_t> bits(output.size());
    for(size_t i=0;i<output.size();++i) {
        uint32_t word;
        std::memcpy(&word,&output[i],sizeof(word));
        auto rounded=static_cast<uint16_t>((word+0x7fffu+((word>>16)&1u))>>16);
        if((rounded&0x7f80u)==0x7f80u)throw std::invalid_argument("W8A8 nonfinite BF16 output");
        bits[i]=rounded;
    }
    return bits;
}
} // namespace k2rt::w8a8
