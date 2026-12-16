/* SPDX-License-Identifier: Apache-2.0 */
#include "tensor/kl1_encoder/host.h"

HostGeometry geometry{};
HostTraffic traffic{};
std::vector<HostRegion> readable, writable;

extern "C" void ENTRY(const float *, const unsigned char *, const unsigned *, float *,
                                      unsigned, unsigned);

extern "C" int fold_host(const void *p, const void *headers, const void *aux, void *y, unsigned k, unsigned n) {
    if (!((k == 2048 && n == 12288) || (k == 4096 && n == 2048))) return 0;
    const unsigned blocks = k / 256, tile_count = n / 32;
    const unsigned p_bytes = n * k / 8, h_bytes = n * blocks * 16;
    const unsigned a_bytes = (blocks * 36 + 63) & ~63U, y_bytes = n * 4;
    alignas(64) static float input_p[3145728 / 4], output[12288];
    alignas(64) static unsigned char input_header[1572864];
    alignas(64) static unsigned input_aux[576 / 4];
    std::memcpy(input_p, p, p_bytes);
    std::memcpy(input_header, headers, h_bytes);
    std::memcpy(input_aux, aux, a_bytes);
    std::memset(output, 0xcd, y_bytes);
    readable = {{input_p,p_bytes},{input_header,h_bytes},{input_aux,a_bytes}};
    traffic = {};
    for (unsigned worker = 0; worker < 64; ++worker) {
        geometry = {worker % 4,worker / 4,4,16};
        writable.clear();
        for (unsigned tile = worker; tile < tile_count; tile += 64)
            writable.push_back({output + tile * 32,128});
        const auto before = traffic.writes;
        ENTRY(input_p,input_header,input_aux,output,k,n);
        assert(traffic.writes - before == writable.size());
    }
    if (traffic.reads != 64 + tile_count * (1 + blocks/4) ||
            traffic.read_bytes != p_bytes + h_bytes + 64*a_bytes || traffic.write_bytes != y_bytes) return 0;
    std::memcpy(y, output, y_bytes);
    return 1;
}
