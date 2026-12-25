// SPDX-License-Identifier: Apache-2.0
// No file access. One causal row, three or four dense little-endian FP32 streams.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
struct Sum {
    double total=0, residual=0;
    void add(double x) {
        const double t=total+x;
        residual += std::abs(total)>=std::abs(x) ? (total-t)+x : (x-t)+total;
        total=t;
    }
    double get() const { return total+residual; }
};
struct Arm {
    std::vector<float> x;
    std::vector<double> p;
    int top=0;
    double z=0;
    double centered(int i) const { return double(x[i])-double(x[top]); }
    double nll(int i) const { return z-centered(i); }
    bool load(const void *src,int n,bool scored) {
        if (!src) return false;
        x.resize(n);
        std::memcpy(x.data(),src,n*sizeof(float));
        for (int i=0;i<n;++i) {
            if (!std::isfinite(x[i])) return false;
            if (x[i]>x[top]) top=i;
        }
        if (scored) {
            p.resize(n);
            Sum sum;
            for (int i=0;i<n;++i) {
                p[i]=std::exp(centered(i));
                sum.add(p[i]);
            }
            const double denom=sum.get();
            z=std::log(denom);
            for (auto &v:p) v/=denom;
        }
        return true;
    }
};

// Nonnegative remainder exp(-t) - 1 + t around zero.
double small(double t) {
    double s=1-t/8;
    for (int j=7;j>=3;--j) s=1-t*s/j;
    return .5*t*t*s;
}

void pair(const Arm &a,const Arm &b,int n,int label,double *out) {
    std::fill_n(out,11,0.);
    out[0]=-1;
    out[4]=a.top;
    out[5]=b.top;
    const bool scored=label>=0;
    if (scored) {
        out[2]=a.nll(label);
        out[3]=b.nll(label);
    }
    if (std::memcmp(a.x.data(),b.x.data(),n*sizeof(float))==0) return;
    Sum sq;
    double peak=0;
    const double shift=double(b.x[a.top])-double(a.x[a.top]);
    const auto change=[&](int i) {
        return (double(b.x[i])-double(a.x[i]))-shift;
    };
    for (int i=0;i<n;++i) {
        if (std::memcmp(&a.x[i],&b.x[i],sizeof(float))!=0) {
            if (out[0]<0) out[0]=i;
            out[1]+=1;
        }
        const double d=double(b.x[i])-double(a.x[i]);
        out[9]=std::max(out[9],std::abs(d));
        sq.add(d*d);
        peak=std::max(peak,std::abs(change(i)));
    }
    out[8]=std::sqrt(sq.get()/n);
    if (!scored || out[9]==0) return;
    const bool close=peak<.125;
    double dz=0;
    if (close) {
        Sum delta;
        for (int i=0;i<n;++i) delta.add(a.p[i]*std::expm1(change(i)));
        dz=std::log1p(delta.get());
    }
    Sum tv,kl;
    for (int i=0;i<n;++i) {
        const double t=close ? dz-change(i) : b.nll(i)-a.nll(i);
        if (i==label) out[6]=t;
        if (t==0) continue;
        const double weight=t>0 ? a.p[i] : b.p[i];
        const double e=std::expm1(-std::abs(t));
        tv.add(-weight*e);
        if (std::abs(t)<.01) kl.add(a.p[i]*small(t));
        else if (t>0) kl.add(a.p[i]*(t+e));
        else kl.add(b.p[i]*(t*std::exp(t)-e));
    }
    out[7]=kl.get();
    out[10]=tv.get()*.5;
}
} // namespace

extern "C" int k2rt_matrix75(int n,int arms,int label,const void *const *data,
                             double *out,int size) noexcept {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    const std::uint32_t endian=1;
    if (*reinterpret_cast<const unsigned char*>(&endian)!=1 || n<2 || n>130560 ||
        (arms!=3 && arms!=4) || label< -1 || label>=n || !data || !out ||
        size!=11*arms*(arms-1)/2) return 1;
    try {
        std::array<Arm,4> a;
        for (int i=0;i<arms;++i) if (!a[i].load(data[i],n,label>=0)) return 2;
        for (int i=0;i<arms;++i) for (int j=i+1;j<arms;++j) {
            pair(a[i],a[j],n,label,out);
            if (!std::all_of(out,out+11,[](double v){return std::isfinite(v);})) return 3;
            out+=11;
        }
        return 0;
    } catch (...) { return 4; }
}
