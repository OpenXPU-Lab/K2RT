// Offline CPU only. Build the input by inverse permutation and count the
// skipped integer in each row. No dependence on SDK or runtime callbacks.
#include <cstdint>
#include <cstdio>
#include <vector>
extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
static void digest(const std::vector<float> &data) {
    unsigned char h[32];
    if(SHA256(reinterpret_cast<const unsigned char*>(data.data()),data.size()*4,h)!=h)
        throw 1;
    for(unsigned char b:h) std::printf("%02x",b);
}
int main() {
    static_assert((1229*2053)%4096==1 && sizeof(float)==4);
    std::vector<float> x(4096*4096),y(4096);
    for(unsigned i=0;i<128;i++) {
        for(unsigned j=0;j<4096;j++) {
            const unsigned row=i*4096+j;
            unsigned sum=0;
            for(unsigned z=1;z<=4096;z++) {
                unsigned col=(1229*(z-1-113*row))%4096;
                unsigned val=z+i+(z>4096-j);
                x[4096*j+col]=float(val);
                sum+=val;
            }
            if(sum!=8390656+row || sum>=(1u<<24)) return 1;
            y[j]=float(sum);
        }
        std::printf("%u ",i*4096);
        digest(x);
        std::printf(" ");
        digest(y);
        std::puts("");
    }
}
