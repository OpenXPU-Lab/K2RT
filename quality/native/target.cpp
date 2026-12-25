// SPDX-License-Identifier: Apache-2.0
// Optional build instead of matrix.cpp. Keep the original pinned matrix ABI.
#include "matrix.cpp"

extern "C" int k2rt_target(int n,int label,const void *data,int *top,double *loss) noexcept {
    const std::uint32_t endian=1;
    if (*reinterpret_cast<const unsigned char*>(&endian)!=1 || n<2 || n>130560 ||
        label< -1 || label>=n || !data || !top || !loss) return 1;
    const auto read=[data](int i) {
        float x;
        std::memcpy(&x,static_cast<const unsigned char*>(data)+sizeof(float)*i,sizeof x);
        return double(x);
    };
    int best=0;
    double peak=read(0);
    for (int i=0;i<n;++i) {
        const double x=read(i);
        if (!std::isfinite(x)) return 2;
        if (x>peak) { best=i; peak=x; }
    }
    double z=0;
    if (label>=0) {
        Sum sum;
        for (int i=0;i<n;++i) sum.add(std::exp(read(i)-peak));
        z=std::log(sum.get())-(read(label)-peak);
        if (!std::isfinite(z) || z<0) return 3;
    }
    *top=best;
    *loss=z;
    return 0;
}
