// Share the immutable qualification harness without changing its pinned translation unit.
#define main format8_smoke_main
#include "check.cpp"
#undef main

#include <limits>

namespace {

constexpr double source_gate = 0.01;
constexpr double integer_gate = 0.000015;
enum class ScaleScope { tensor, column, k_block_column };

float decode_half(uint16_t bits) {
    const unsigned exp = (bits >> 10) & 31, frac = bits & 1023;
    require(exp < 31, "nonfinite real Q8 weight scale");
    const float magnitude = std::ldexp(float(frac + (exp ? 1024u : 0u)), exp ? int(exp) - 25 : -24);
    return bits & 0x8000 ? -magnitude : magnitude;
}

struct Dataset {
    Shape s;
    std::vector<float> activation, weight, reference;

    Dataset(Shape shape, unsigned seed, const std::string &pattern, const char *weights)
        : s(shape), activation(size_t(s.m)*s.k), weight(size_t(s.n)*s.k), reference(size_t(s.m)*s.n) {
        require(pattern == "normal" || pattern == "spike" || pattern == "tiny" || pattern == "real", "dataset name");
        for (size_t i = 0; i < activation.size(); ++i)
            activation[i] = float(int(mix(seed + uint32_t(i) + 0xcbe32657u) % 32749u) - 16374) / 12311.0f;
        if (pattern == "real") {
            std::ifstream stream(weights, std::ios::binary);
            std::array<uint8_t, 34> block{};
            for (size_t i = 0; i < weight.size(); i += 32) {
                require(bool(stream.read(reinterpret_cast<char *>(block.data()), block.size())), "truncated real Q8 slice");
                const float scale = decode_half(uint16_t(block[0] | (unsigned(block[1]) << 8)));
                for (unsigned j = 0; j < 32; ++j) {
                    const int u = block[j + 2];
                    weight[i + j] = scale * (u < 128 ? u : u - 256);
                }
            }
            require(stream.peek() == EOF && !stream.bad(), "unexpected real weight tail");
        } else {
            require(std::string(weights) == "-", "synthetic dataset must not accept weight bytes");
            for (size_t i = 0; i < weight.size(); ++i)
                weight[i] = float(int(mix(seed * 31u + uint32_t(i) + 0x58f1981cu) % 32749u) - 16374) / 16057.0f;
        }
        if (pattern == "spike") {
            activation[0] = 96.f;
            weight[1] = 64.f;
            weight[s.k + 7] = -128.f;
            weight[2 * s.k + s.k / 2 + 1] = 80.f;
        }
        if (pattern == "tiny") {
            for (float &x : activation) x = std::ldexp(x, -34);
            for (float &x : weight) x = std::ldexp(x, -28);
        }
        for (unsigned row = 0; row < s.m; ++row) {
            for (unsigned col = 0; col < s.n; ++col) {
                double dot = 0;
                for (unsigned j = s.k; j-- > 0;)
                    dot += double(activation[size_t(row) * s.k + j]) * weight[size_t(col) * s.k + j];
                reference[size_t(row) * s.n + col] = float(dot);
            }
        }
    }
};

template<class Q>
unsigned safe_limit(unsigned k) {
    if constexpr (std::is_same_v<Q, int8_t>) return 127;
    constexpr uint64_t bound = INT32_MAX;
    unsigned proposed = std::min(32767u, unsigned(std::sqrt(double(bound / k))));
    while (uint64_t(k) * proposed * proposed > bound) --proposed;
    require(proposed > 127, "safe I16 range no larger than A8");
    return proposed;
}

template<class Q>
size_t append(std::vector<uint8_t> &destination, const std::vector<Q> &codes) {
    const size_t first = (destination.size() + 63) & ~size_t(63);
    destination.resize(first + codes.size() * sizeof(Q));
    std::memcpy(destination.data() + first, codes.data(), codes.size() * sizeof(Q));
    return first;
}

struct Partition {
    unsigned k, code_limit;
    size_t x, w;
    std::vector<double> a_scale, w_scale;
    std::vector<float> raw_expected;
};

struct Candidate {
    const char *name;
    bool i16;
    std::vector<Partition> partitions;
    std::vector<uint64_t> intervals;
    double source_l2 = 0, worst_row_l2 = 0;
    bool admitted = false;
};

template<class Q>
Candidate prepare(const Dataset &f, const char *name, ScaleScope scope, std::vector<uint8_t> &activations,
                  std::vector<uint8_t> &weights) {
    const auto [m, n, whole_k] = f.s;
    const unsigned k = scope == ScaleScope::k_block_column ? whole_k / 2 : whole_k;
    const unsigned level = safe_limit<Q>(k);
    const auto encode = [level](float value, double step) {
        const auto code = std::lround(double(value) / step);
        require(std::abs(code) <= long(level), "quantization range");
        return static_cast<Q>(code);
    };
    const auto step = [level](float peak) { return peak > 0 ? double(peak) / level : 1.; };
    std::vector<double> a_scale(m);
    for (unsigned row = 0; row < m; ++row) {
        float peak = 0;
        for (unsigned i = 0; i < whole_k; ++i) peak = std::max(peak, std::abs(f.activation[size_t(row) * whole_k + i]));
        a_scale[row] = step(peak);
    }
    Candidate result{name, std::is_same_v<Q, int16_t>, {}, {}};
    for (unsigned offset = 0; offset < whole_k; offset += k) {
        std::vector<Q> a(size_t(m)*k), w(size_t(n)*k);
        std::vector<float> peaks(n);
        for (unsigned col = 0; col < n; ++col) {
            for (unsigned i = 0; i < k; ++i)
                peaks[col] = std::max(peaks[col], std::abs(f.weight[size_t(col)*whole_k + offset + i]));
        }
        if (scope == ScaleScope::tensor) {
            const auto all = *std::max_element(peaks.begin(), peaks.end());
            std::fill(peaks.begin(), peaks.end(), all);
        }
        std::vector<double> w_scale(n);
        for (unsigned col = 0; col < n; ++col) {
            w_scale[col] = step(peaks[col]);
            for (unsigned i = 0; i < k; ++i) w[size_t(col)*k+i] = encode(f.weight[size_t(col)*whole_k+offset+i], w_scale[col]);
        }
        for (unsigned row = 0; row < m; ++row)
            for (unsigned i = 0; i < k; ++i) a[size_t(row)*k+i] = encode(f.activation[size_t(row)*whole_k+offset+i], a_scale[row]);
        std::vector<float> dots(size_t(m)*n);
        for (unsigned row = 0; row < m; ++row) {
            for (unsigned col = 0; col < n; ++col) {
                int64_t dot = 0;
                for (unsigned i = k; i-- > 0;) dot += int64_t(a[size_t(row)*k+i]) * w[size_t(col)*k+i];
                require(std::abs(dot) <= INT32_MAX, "signed dot domain");
                dots[size_t(row)*n+col] = float(dot);
            }
        }
        result.partitions.push_back({k, level, append(activations, a), append(weights, w), a_scale, std::move(w_scale), std::move(dots)});
    }
    return result;
}

double worst_row(const std::vector<float> &actual, const std::vector<float> &ref, unsigned n) {
    double worst = 0;
    for (size_t first = 0; first < ref.size(); first += n) {
        double energy = 0, residual = 0;
        for (size_t i = first; i < first + n; ++i) {
            const double diff = double(actual[i]) - ref[i];
            residual += diff * diff;
            energy += double(ref[i]) * ref[i];
        }
        if (residual) worst = std::max(worst, energy ? std::sqrt(residual / energy) : std::numeric_limits<double>::infinity());
    }
    return worst;
}

template<class Q>
Timing launch(Device &device, const Partition &part, const Dataset &f, unsigned amax, unsigned wmax) {
    auto &b = device.regions;
    b[2].reset();
    b[9].reset();
    const xdnn::Activation_t linear(xdnn::Activation_t::LINEAR);
    const auto *a = reinterpret_cast<const Q *>(b[0].view<uint8_t>() + part.x);
    const auto *w = reinterpret_cast<const Q *>(b[1].view<uint8_t>() + part.w);
    const auto begin = now();
    const int rc = xdnn::fc_fusion<Q,Q,float,Q>(device.context, a, w, b[2].view<float>(), f.s.m, f.s.n, part.k, false, true,
        b[amax].view<float>(), b[wmax].view<float>(), b[9].view<float>(), part.k, part.k, f.s.n, 1.f, 0.f, nullptr, linear);
    const auto enqueued = now();
    sdk(xpu_wait(device.stream));
    const auto end = now();
    sdk(rc);
    b[9].check(4 * sizeof(float));
    return {enqueued-begin,end-begin};
}

void run(const Dataset &f, const char *pattern, unsigned seed, unsigned pd, unsigned rounds) {
    const auto prepared = now();
    std::vector<uint8_t> activations, weights;
    std::array<Candidate, 5> candidates{
        prepare<int8_t>(f,"a8-column",ScaleScope::column,activations,weights),
        prepare<int16_t>(f,"i16-column",ScaleScope::column,activations,weights),
        prepare<int16_t>(f,"i16-tensor",ScaleScope::tensor,activations,weights),
        prepare<int8_t>(f,"a8-kblock",ScaleScope::k_block_column,activations,weights),
        prepare<int16_t>(f,"i16-kblock",ScaleScope::k_block_column,activations,weights),
    };
    const auto prepare_ns = now() - prepared;
    const size_t words = size_t(f.s.m)*f.s.n;
    Device device(activations.size(), weights.size(), 4*words, 4*words);
    auto &b = device.regions;
    b[0].set(activations.data(), activations.size());
    b[1].set(weights.data(), weights.size());
    b[2].set_sentinel();
    b[6].set_scale(127);
    b[7].set_scale(127);
    b[8].set_scale(32767);
    std::array<float, scale_bytes / sizeof(float)> i16_scale;
    i16_scale.fill(32767);
    require(b[5].bytes() >= sizeof(i16_scale), "I16 Wmax storage");
    std::memcpy(b[5].initial.data()+guard, i16_scale.data(), sizeof(i16_scale));
    b[9].set_scale(0);
    phase = "float-source cold resident owner";
    const auto cold = now();
    device.open(pd);
    std::printf("{\"event\":\"adaptive_config\",\"pattern\":\"%s\",\"pd\":%u,\"m\":%u,\"n\":%u,\"k\":%u,\"seed\":%u,"
                "\"prepare_ns\":%llu,\"open_ns\":%llu,\"source_gate\":%.6g,\"integer_gate\":%.6g}\n",
                pattern,pd,f.s.m,f.s.n,f.s.k,seed,(unsigned long long)prepare_ns,(unsigned long long)(now()-cold),source_gate,integer_gate);
    save("source-x.f32",f.activation);
    save("source-w.f32",f.weight);
    save("source-reference.f32",f.reference);
    size_t calls = 0;
    for (unsigned round = 0; round < rounds; ++round) {
        for (size_t slot = 0; slot < candidates.size(); ++slot) {
            auto &candidate = candidates[(seed + round) % 2 ? candidates.size()-1-slot : slot];
            phase = candidate.name;
            std::vector<double> accumulated(words), expected(words);
            uint64_t compute = 0, restore = 0;
            double raw_l2 = 0;
            for (const auto &part : candidate.partitions) {
                const auto timing = candidate.i16 ? launch<int16_t>(device,part,f,8,5) : launch<int8_t>(device,part,f,6,7);
                compute += timing.wait;
                ++calls;
                const auto raw = read_y<float>(b[2]);
                raw_l2 = std::max(raw_l2,compare(raw,part.raw_expected).l2);
                const auto start = now();
                for (unsigned row = 0; row < f.s.m; ++row) {
                    for (unsigned col = 0; col < f.s.n; ++col) {
                        const size_t i = size_t(row)*f.s.n+col;
                        const double scale = part.a_scale[row]*part.w_scale[col];
                        accumulated[i] += double(raw[i])*scale;
                        expected[i] += double(part.raw_expected[i])*scale;
                    }
                }
                restore += now()-start;
            }
            std::vector<float> result(accumulated.begin(),accumulated.end()), quantized(expected.begin(),expected.end());
            const auto integer_error = compare(result,quantized);
            require(raw_l2 <= integer_gate && integer_error.l2 <= integer_gate, "SDK output differs from integer reference");
            const auto error = compare(result,f.reference);
            const auto worst = worst_row(result,f.reference,f.s.n);
            require(std::isfinite(worst), "nonzero output for zero-reference row");
            if (round) candidate.admitted &= error.l2 <= source_gate && worst <= source_gate;
            else candidate.admitted = error.l2 <= source_gate && worst <= source_gate;
            candidate.source_l2 = std::max(candidate.source_l2,error.l2);
            candidate.worst_row_l2 = std::max(candidate.worst_row_l2,worst);
            candidate.intervals.push_back(compute+restore);
            std::printf("{\"event\":\"adaptive_candidate\",\"route\":\"%s\",\"round\":%u,\"slot\":%zu,\"parts\":%zu,\"code_limit\":%u,"
                        "\"submit_wait_ns\":%llu,\"host_restore_ns\":%llu,\"raw_integer_l2\":%.9g,\"restored_integer_l2\":%.9g,"
                        "\"source_l2\":%.9g,\"worst_row_l2\":%.9g,\"max_abs\":%.9g}\n",candidate.name,round,slot,
                        candidate.partitions.size(),candidate.partitions.front().code_limit,(unsigned long long)compute,(unsigned long long)restore,
                        raw_l2,integer_error.l2,error.l2,worst,error.max_abs);
            save((std::string(candidate.name)+".f32").c_str(),result);
        }
        for (unsigned i : {0u,1u,5u,6u,7u,8u}) b[i].check(0);
    }
    const Candidate *selected = nullptr;
    for (const Candidate &candidate : candidates) {
        if (!candidate.admitted) continue;
        if (!selected || (selected->i16 && !candidate.i16) ||
                (selected->i16 == candidate.i16 && candidate.intervals.back() < selected->intervals.back())) selected = &candidate;
    }
    phase = "retire adaptive owner";
    sdk(device.close());
    std::printf("{\"event\":\"adaptive_pass\",\"calls\":%zu,\"candidate_words\":%zu,\"selected\":\"%s\"}\n",calls,
                candidates.size()*words*rounds,selected ? selected->name : "hold");
}

}  // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    try {
        require(argc==11,"expected PATTERN PD M N K ROUNDS SEED WEIGHT XRE XDNN");
        const auto pd=number(argv[2],1),rounds=number(argv[6],4),seed=number(argv[7],65535);
        const Shape shape{number(argv[3],32),number(argv[4],256),number(argv[5],4096)};
        require(shape.m && shape.n && shape.n%64==0 && shape.k>=1024 && shape.k%128==0 && rounds>=2,"adaptive shape");
        phase="identified SDK";
        check_library(dlsym(RTLD_DEFAULT,"xpu_wait"),argv[9]);
        check_library(reinterpret_cast<const void *>(&xdnn::create_context),argv[10]);
        const Dataset f(shape,seed,argv[1],argv[8]);
        run(f,argv[1],seed,pd,rounds);
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr,"adaptive8 phase=%s error=%s\n",phase,error.what());
        return 1;
    }
}
