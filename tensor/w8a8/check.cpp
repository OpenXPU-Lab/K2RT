#include "w8a8.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace k2rt::w8a8;

static void require(bool condition,const char *reason) {
    if(!condition)throw std::runtime_error(reason);
}

template<typename Fn>
static void reject(Fn apply,const char *reason) {
    try { apply(); }
    catch(const std::exception& error) {
        if(std::string(error.what()).find(reason)!=std::string::npos)return;
        throw;
    }
    throw std::runtime_error(std::string("accepted: ")+reason);
}

static void compare(uint32_t rows,uint32_t inner,uint32_t cols,bool legacy=false,bool largest=false) {
    const auto a_count=size_t(rows)*inner, w_count=size_t(cols)*inner;
    Activations a{rows,inner,std::vector<int8_t>(a_count),std::vector<float>(rows)};
    Weights w{cols,inner,std::vector<int8_t>(w_count),std::vector<float>(cols)};
    for(size_t i=0;i<a_count;++i)a.values[i]=largest?127:int8_t(int((i*71)%255)-127);
    for(size_t i=0;i<w_count;++i)w.values[i]=largest?127:int8_t(int((i*121+13)%255)-127);
    for(uint32_t i=0;i<rows;++i)a.scales[i]=0.125f*float(i+1);
    for(uint32_t i=0;i<cols;++i)w.scales[i]=0.03125f*float(i+1);
    if(legacy) { a.values.back()=-128; w.values.back()=-128; }
    auto actual=dot(a,w);
    auto real=dequantize(a,w,actual,std::vector<float>(cols,0.125f));
    for(uint32_t row=0;row<rows;++row)
        for(uint32_t col=0;col<cols;++col) {
            int64_t expected=0;
            for(uint32_t k=0;k<inner;++k)
                expected+=int64_t(a.values[size_t(row)*inner+k])*w.values[size_t(col)*inner+k];
            auto index=size_t(row)*cols+col;
            require(actual[index]==expected,"W8A8 dot mismatch");
            require(real[index]==std::fma(float(expected)*w.scales[col],a.scales[row],0.125f),
                    "W8A8 dequantization mismatch");
        }
    std::cout << "exact " << rows << 'x' << inner << 'x' << cols << " signed_min=" << legacy
              << " full_magnitude=" << largest << '\n';
}

static uint16_t read_bf16(const std::string& path) {
    std::ifstream file(path,std::ios::binary);
    const int lo=file.get(),hi=file.get();
    require(lo!=EOF && hi!=EOF && file.get()==EOF,"wrong BF16 scalar extent");
    return uint16_t(lo|(hi<<8));
}

static float expand_bf16(uint16_t bits) {
    const uint32_t word=uint32_t(bits)<<16;
    float value;
    std::memcpy(&value,&word,sizeof(word));
    return value;
}

static void model_row(const std::string& dir,const char *name,uint32_t inner,bool with_bias) {
    const std::string prefix=dir+"/"+name+"/";
    Weights weights{1,inner,std::vector<int8_t>(inner),{}};
    std::ifstream weight(prefix+"weight.row",std::ios::binary);
    require(bool(weight.read(reinterpret_cast<char*>(weights.values.data()),inner)) &&
            weight.get()==EOF,"wrong model row extent");
    const float weight_scale=expand_bf16(read_bf16(prefix+"weight_scale.row"));
    weights.scales.push_back(weight_scale);
    std::vector<uint16_t> bias;
    if(with_bias)bias.push_back(read_bf16(prefix+"bias.row"));
    const float activation_scales[]={0.25f,2.0f};
    std::vector<uint16_t> synthetic(size_t(2)*inner);
    int32_t expected[2]{};
    for(uint32_t token=0;token<2;++token)
        for(uint32_t k=0;k<inner;++k) {
            const int q=k?int((k*29+token*31)%255)-127:127;
            const float value=float(q)*activation_scales[token];
            uint32_t bits;
            std::memcpy(&bits,&value,sizeof(bits));
            require((bits&0xffffu)==0,"synthetic activation is not exactly BF16");
            synthetic[size_t(token)*inner+k]=static_cast<uint16_t>(bits>>16);
            expected[token]+=q*weights.values[k];
        }
    auto activations=quantize_bf16(synthetic,2,inner);
    auto observed=dot(activations,weights);
    auto scaled=dequantize(activations,weights,observed);
    auto contribution=dequantize_bf16(activations,weights,observed);
    auto output=dequantize_bf16(activations,weights,observed,bias);
    for(unsigned token=0;token<2;++token) {
        require(activations.scales[token]==activation_scales[token],"synthetic dynamic scale differs");
        require(observed[token]==expected[token],"model checkpoint row dot mismatch");
        require(scaled[token]==(float(expected[token])*weight_scale)*activation_scales[token],
                "model checkpoint row scaled output mismatch");
    }
    std::cout << "real checkpoint row " << name << " K=" << inner << " W_scale=" << weight_scale
              << " synthetic_tokens=2 exact_I32=" << observed[0] << ',' << observed[1]
              << " BF16_bits=" << contribution[0] << ',' << contribution[1]
              << " bias_bits=" << (with_bias?std::to_string(bias[0]):"none")
              << " output_BF16_bits=" << output[0] << ',' << output[1] << '\n';
}

int main(int argc,char **argv) {
    if(argc!=1 && argc!=2)return 2;
    auto a=quantize({-127.0f,-2.5f,-1.5f,-0.5f,0.5f,1.5f,2.5f,127.0f,
                      0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f},2,8);
    require(a.values==std::vector<int8_t>({-127,-2,-2,0,0,2,2,127,0,0,0,0,0,0,0,0}) &&
            a.scales==std::vector<float>({1.0f,0.0f}),"W8A8 RNE and zero scale");
    require(quantize_bf16({0x3f90,0x3f10},1,2).values==std::vector<int8_t>({127,64}),
            "W8A8 CUDA-order BF16 quantization boundary");
    auto from_bf16=quantize_bf16({0x3f80,0xc000,0x4100,0xc180,0x0000,0x8000},3,2);
    auto from_f32=quantize({1.0f,-2.0f,8.0f,-16.0f,0.0f,-0.0f},3,2);
    require(from_bf16.values==from_f32.values && from_bf16.scales==from_f32.scales &&
            from_bf16.scales[0]!=from_bf16.scales[1],"W8A8 BF16 per-token scale");
    reject([]{quantize({std::numeric_limits<float>::denorm_min()},1,1);},"activation scale underflow");
    reject([]{quantize_bf16({0x7fc0},1,1);},"nonfinite input");
    reject([]{quantize({std::numeric_limits<float>::infinity()},1,1);},"nonfinite input");
    reject([]{quantize({1.0f},2,1);},"input extent");
    Weights malformed{1,8,std::vector<int8_t>(8),{0.0f}};
    reject([&]{dot(a,malformed);},"scale must be positive");
    const Weights bfloat_test{2,8,std::vector<int8_t>(16),{0.00390625f,0.01171875f}};
    require(dequantize_bf16(a,bfloat_test,{1,1,0,0},{0x3f80,0x3f80})==
            std::vector<uint16_t>({0x3f80,0x3f82,0x3f80,0x3f80}),"W8A8 BF16 bias and output ties");
    reject([&]{dequantize_bf16(a,bfloat_test,{0,0,0,0},{0x7f80,0});},"nonfinite bias");
    reject([&]{dequantize(a,bfloat_test,{0,0,0,1});},"zero-scale accumulator");
    Activations invalid_zero=a;
    invalid_zero.values.back()=1;
    reject([&]{dot(invalid_zero,bfloat_test);},"nonzero row with zero activation scale");
    const Activations epilogue{1,2048,std::vector<int8_t>(2048,127),{0.00055694580078125f}};
    const Weights epilogue_weights{1,2048,std::vector<int8_t>(2048,127),{0.15625f}};
    require(dequantize_bf16(epilogue,epilogue_weights,{16777217})==std::vector<uint16_t>({0x44b6}),
            "W8A8 CUTLASS FP32 epilogue boundary");
    require(setenv("K2RT_MOCK_FAIL","submit",1)==0,"setup mock failure");
    Weights single{1,8,std::vector<int8_t>(8,1),{1.0f}};
    reject([&]{dot(a,single);},"FC completion");
    require(unsetenv("K2RT_MOCK_FAIL")==0,"clear mock failure");
    require(setenv("K2RT_MOCK_FAIL","output",1)==0,"setup mock invalid output");
    const Activations full{1,1,{127},{1.0f}};
    const Weights full_weight{1,1,{127},{1.0f}};
    reject([&]{dot(full,full_weight);},"FC result outside exact FP32 integer range");
    require(unsetenv("K2RT_MOCK_FAIL")==0,"clear mock invalid output");
    compare(1,2048,128,false,true);
    compare(1,3584,129);
    compare(1,6144,129);
    compare(1,8192,129);
    compare(1,18944,129);
    compare(3,1025,35,true);
    if(argc==2) {
        model_row(argv[1],"q3",2048,false);
        model_row(argv[1],"q25",3584,true);
    }
    std::cout << "dynamic quantization, public ABI products and dequantization PASS\n";
}
