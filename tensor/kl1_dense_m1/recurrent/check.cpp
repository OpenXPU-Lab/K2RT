/* SPDX-License-Identifier: Apache-2.0 */
#define ENTRY host_gdn_step
#include "gdn_step.xpu"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

alignas(64) static float state[state_words], chain[state_words], packet[input_words];
alignas(64) static float out_storage[state_words+32], y_storage[ywords+32];
static float *const out = out_storage+16, *const y = y_storage+16;
static std::array<unsigned,state_words/16> in_hits, out_hits;
static std::array<unsigned,ywords/16> y_hits;

template<class T> static std::vector<T> read(const std::string &path,unsigned n) {
    std::ifstream in(path,std::ios::binary);
    std::vector<T> data(n);
    assert(in.read(reinterpret_cast<char *>(data.data()),n*sizeof(T)));
    assert(in.peek() == std::char_traits<char>::eof());
    return data;
}

static void write(const std::string &path,const float *p,unsigned n) {
    std::ofstream out_file(path,std::ios::binary);
    out_file.exceptions(std::ios::badbit | std::ios::failbit);
    out_file.write(reinterpret_cast<const char *>(p),n*sizeof(float));
    out_file.close();
}

static void reset(const float *in) {
    std::fill(out_storage,out_storage+state_words+32,42.0f);
    std::fill(y_storage,y_storage+ywords+32,42.0f);
    in_hits.fill(0); out_hits.fill(0); y_hits.fill(0);
    rows12::si = {reinterpret_cast<uintptr_t>(in),4*state_words};
    rows12::packet = {reinterpret_cast<uintptr_t>(packet),sizeof packet};
    rows12::so = {reinterpret_cast<uintptr_t>(out),4*state_words};
    rows12::y = {reinterpret_cast<uintptr_t>(y),4*ywords};
    rows12::in_hits = in_hits.data(); rows12::out_hits = out_hits.data(); rows12::y_hits = y_hits.data();
    rows12::read_state = rows12::read_packet = rows12::write_state = rows12::write_y = rows12::packet_bytes = 0;
}

static void run(const float *in = state,const float *p = packet,float *next = out,float *scores = y,
                unsigned d = dim,unsigned h = v_heads) {
    reset(in);
    for (rows12::lane = 0; rows12::lane < 64; ++rows12::lane) host_gdn_step(in,p,next,scores,d,h);
    for (unsigned i = 0; i < 16; ++i) {
        assert(out_storage[i] == 42.0f && out[state_words+i] == 42.0f);
        assert(y_storage[i] == 42.0f && y[ywords+i] == 42.0f);
    }
}

static void coverage() {
    assert(rows12::read_state == 256 && rows12::write_state == 256 && rows12::write_y == 64);
    assert(rows12::read_packet == 320 && rows12::packet_bytes == 90112);
    for (unsigned n : in_hits) assert(n == 1);
    for (unsigned n : out_hits) assert(n == 1);
    for (unsigned n : y_hits) assert(n == 1);
}

static void illegal() {
    assert(rows12::read_state == 0 && rows12::write_state == 0 && rows12::write_y == 0 && rows12::read_packet == 0);
    for (float a : out_storage) assert(a == 42.0f);
    for (float a : y_storage) assert(a == 42.0f);
}

static float rounded(double x,bool ftz) {
    const float f = static_cast<float>(x);
    return ftz && std::fpclassify(f) == FP_SUBNORMAL ? std::copysign(0.0f,f) : f;
}

static float host_dot(const float *a,const float *b,bool ftz) {
    auto sum = [ftz](float l,float r) { return rounded(double(l)+r,ftz); };
    std::array<float,32> parts{};
    for (unsigned i = 0; i < 128; ++i) {
        const unsigned lane = i%32;
        parts[lane] = sum(parts[lane],rounded(double(a[i])*b[i],ftz));
    }
    float lanes[8];
    for (unsigned i = 0; i < 8; ++i) lanes[i] = sum(sum(parts[i],parts[i+16]),sum(parts[i+8],parts[i+24]));
    for (unsigned i = 0; i < 4; ++i) lanes[i] = sum(lanes[i],lanes[i+4]);
    return sum(sum(lanes[0],lanes[1]),sum(lanes[2],lanes[3]));
}

static void same_reference(const float *before,std::vector<float> &next,std::vector<float> &scores,bool ftz) {
    const float scale = 1.0f/std::sqrt(128.0f);
    for (unsigned row = 0; row < ywords; ++row) {
        const unsigned h = row/128, qh = h%16;
        const auto *q = packet+128*qh;
        const auto *k = packet+2048+128*qh;
        float *result = next.data()+row*128;
        for (unsigned i = 0; i < 128; ++i)
            result[i] = rounded(double(rounded(before[row*128+i],ftz))*rounded(packet[8192+h],ftz),ftz);
        const float delta = rounded(double(rounded(double(packet[4096+row])-host_dot(result,k,ftz),ftz))*
                                    rounded(packet[8224+h],ftz),ftz);
        for (unsigned i = 0; i < 128; ++i) result[i] = rounded(double(result[i])+rounded(double(k[i])*delta,ftz),ftz);
        scores[row] = rounded(double(host_dot(result,q,ftz))*scale,ftz);
    }
}

static void fp64_reference(const float *before,std::vector<double> &next,std::vector<double> &scores) {
    for (unsigned row = 0; row < ywords; ++row) {
        const unsigned h = row/128, qh = h%16;
        const auto *q = packet+128*qh;
        const auto *k = packet+2048+128*qh;
        auto *s = next.data()+row*128;
        double dot = 0.0;
        for (unsigned i = 0; i < 128; ++i) {
            s[i] = double(before[row*128+i])*packet[8192+h];
            dot += s[i]*k[i];
        }
        const double delta = (packet[4096+row]-dot)*packet[8224+h];
        double score = 0.0;
        for (unsigned i = 0; i < 128; ++i) {
            s[i] += delta*k[i];
            score += s[i]*q[i];
        }
        scores[row] = score/std::sqrt(128.0);
    }
}

struct Error { unsigned changed = 0; double max_abs = 0, relative = 0; };
template<class T> static Error compare(const float *actual,const T *expected,unsigned n) {
    Error result;
    double sum = 0, denom = 0;
    for (unsigned i = 0; i < n; ++i) {
        assert(std::isfinite(actual[i]) && std::isfinite(expected[i]));
        result.changed += rows12::word(actual[i]) != rows12::word(static_cast<float>(expected[i]));
        const double diff = actual[i]-double(expected[i]);
        result.max_abs = std::max(result.max_abs,std::abs(diff));
        sum += diff*diff;
        denom += double(expected[i])*expected[i];
    }
    result.relative = denom ? std::sqrt(sum/denom) : std::sqrt(sum);
    return result;
}

static void metric(unsigned step,const char *reference,const char *tensor,Error e) {
    std::cout << step << '\t' << reference << '\t' << tensor << '\t' << e.changed
              << '\t' << e.max_abs << '\t' << e.relative << '\n';
}

static void real(const std::string &path,const std::string &output_path) {
    std::cout << "step\tcomparison\ttensor\tdifferent_words\tmax_abs\trel_l2\n" << std::setprecision(11);
    for (unsigned step = 1; step <= 3; ++step) {
        const auto p = path+"/step"+std::to_string(step)+"/";
        const auto original = read<float>(p+"state-in.f32",state_words);
        const auto state_gold = read<float>(p+"state-out.f32",state_words);
        const auto y_gold = read<float>(p+"y-capture.f32",ywords);
        std::copy(original.begin(),original.end(),state);
        for (const auto &field : {std::pair<const char *,unsigned>{"q",qoff},{"k",koff},{"v",voff},
                                  {"decay-reference",decay_off},{"beta",beta_off}}) {
            const auto field_data = read<float>(p+field.first+".f32",field.second >= decay_off ? 32 : (field.second == voff ? 4096 : 2048));
            std::copy(field_data.begin(),field_data.end(),packet+field.second);
        }
        const std::vector<float> original_packet(packet,packet+input_words);
        run(); coverage();
        assert(!std::memcmp(state,original.data(),state_words*4) && !std::memcmp(packet,original_packet.data(),input_words*4));
        std::vector<float> ref_state(state_words), ref_y(ywords);
        same_reference(state,ref_state,ref_y,true);
        assert(!std::memcmp(out,ref_state.data(),state_words*4) && !std::memcmp(y,ref_y.data(),ywords*4));
        const auto out_dir = output_path+"/step"+std::to_string(step);
        assert(std::filesystem::create_directory(out_dir));
        write(out_dir+"/input-pack.f32",packet,input_words);
        write(out_dir+"/new-state-gold.f32",ref_state.data(),state_words);
        write(out_dir+"/y-gold.f32",ref_y.data(),ywords);
        const Error s_direct = compare(out,state_gold.data(),state_words), y_direct = compare(y,y_gold.data(),ywords);
        assert(s_direct.relative <= 2e-6 && y_direct.relative <= 2e-6);
        metric(step,"ggml_direct","state",s_direct); metric(step,"ggml_direct","y",y_direct);
        same_reference(state,ref_state,ref_y,false);
        metric(step,"gradual_nonfused","state",compare(out,ref_state.data(),state_words));
        metric(step,"gradual_nonfused","y",compare(y,ref_y.data(),ywords));
        std::vector<double> dbl_state(state_words), dbl_y(ywords);
        fp64_reference(state,dbl_state,dbl_y);
        metric(step,"fp64_precomputed_decay","state",compare(out,dbl_state.data(),state_words));
        metric(step,"fp64_precomputed_decay","y",compare(y,dbl_y.data(),ywords));
        if (step == 1) std::copy(original.begin(),original.end(),chain);
        run(chain); coverage();
        const auto s_chain = compare(out,state_gold.data(),state_words), y_chain = compare(y,y_gold.data(),ywords);
        assert(s_chain.relative <= 2e-6 && y_chain.relative <= 2e-6);
        metric(step,"ggml_chain","state",s_chain); metric(step,"ggml_chain","y",y_chain);
        std::copy(out,out+state_words,chain);
        if (step == 2) {
            run(); coverage();
            const std::vector<float> staged(out,out+state_words), staged_y(y,y+ywords);
            // Drop both staged outputs and retry with the immutable old state.
            run(); coverage();
            assert(!std::memcmp(state,original.data(),state_words*4));
            assert(!std::memcmp(out,staged.data(),state_words*4) && !std::memcmp(y,staged_y.data(),ywords*4));
            std::copy(staged.begin(),staged.end(),state);
            run(); coverage();
            const auto err = compare(y,staged_y.data(),ywords);
            assert(err.relative > 0);
            metric(step,"stale_start_vs_retry","y",err);
            std::copy(original.begin(),original.end(),state);
        }
    }
}

static void bounds() {
    run(state,packet,out,y,64,32); illegal();
    run(state,packet,out,y,128,16); illegal();
    run(state,packet,state,y); illegal();
    run(state,packet,out,out+16); illegal();
    run(state,packet+1,out,y); illegal();
    run(state+1,packet,out,y); illegal();
    run(state,packet,out,y+1); illegal();
    run(nullptr,packet,out,y); illegal();
    const float v = state[0];
    state[0] = rows12::value(0x7f800000U);
    run(); coverage();
    for (unsigned i = 0; i < dim; ++i) assert(rows12::word(out[i]) == qnan);
    assert(rows12::word(y[0]) == qnan && std::isfinite(y[1]));
    state[0] = v;
    packet[8192+31] = 1.5f;
    run(); coverage();
    for (unsigned i = 0; i < ywords; ++i)
        assert(i/128 == 31 ? rows12::word(y[i]) == qnan : std::isfinite(y[i]));
    std::fill(state,state+state_words,0.0f);
    std::fill(packet,packet+input_words,0.0f);
    state[0] = rows12::value(1);
    packet[0] = 1.0f;
    packet[8192] = 1.0f;
    run(); coverage();
    assert(rows12::word(out[0]) == 0 && rows12::word(y[0]) == 0);
    for (unsigned h = 0; h < 16; ++h) {
        packet[h*128+h] = 1.0f;
        packet[2048+h*128+h] = 1.0f;
    }
    for (unsigned h = 0; h < 32; ++h) {
        packet[4096+h*128+7] = float(h+1);
        packet[8224+h] = 1.0f;
    }
    run(); coverage();
    for (unsigned h = 0; h < 32; ++h) {
        const unsigned row = h*128+7;
        for (unsigned i = 0; i < 128; ++i) assert(out[row*128+i] == (i == h%16 ? float(h+1) : 0.0f));
        assert(y[row] == float(h+1)*(1.0f/std::sqrt(128.0f)));
        assert(y[row+1] == 0.0f);
    }
    std::cerr << "PASS immutable inputs, rollback/retry, Q/K modulo mapping, invalid geometry and alias no DMA, finite guard, all DMA sectors exactly once\n";
}

int main(int argc,char **argv) {
    assert(argc == 3);
    real(argv[1],argv[2]);
    bounds();
}
