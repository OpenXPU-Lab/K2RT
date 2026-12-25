// UnagiDojyou/kunlunK200_lib 6c710210 MIT. See LICENSE.upstream
std::vector<unsigned char> q6_pack(const void *raw, size_t bytes, const Q6KInfo &a) {
    require(raw && bytes==(size_t)a.n*(a.k/256)*210);
    std::vector<unsigned char> pack(a.payload_bytes,0);
    const int groups=a.k/16;
    for (int row=0;row<a.n;++row) {
        for (int block=0;block<a.k/256;++block) {
            auto *b=(const unsigned char*)raw+((size_t)row*(a.k/256)+block)*210;
            unsigned h=b[208]|b[209]<<8;
            int exponent=(h>>10)&31;
            require(exponent!=31);
            float d=std::ldexp(float((h&1023)+(exponent?1024:0)),exponent?exponent-25:-24);
            if(h&32768)d=-d;
            for (int subgroup=0;subgroup<16;++subgroup) {
                int g=block*16+subgroup;
                // A product of an FP16 value and signed INT8 is exact in FP32.
                float scale=d*(int8_t)b[192+subgroup];
                size_t ix=((size_t)(row/32)*groups+g)*32+row%32;
                std::memcpy(pack.data()+a.scale_offset+ix*4,&scale,4);
                for (int j=0;j<16;++j) {
                    int p=subgroup*16+j, half=p/128, l=p%32, lane=p%128/32;
                    int lo=half*64+l+(lane%2)*32;
                    int q=((lane<2?b[lo]&15:b[lo]>>4)|(((b[128+half*32+l]>>(lane*2))&3)<<4))-32;
                    pack[((size_t)(row/32)*groups+g)*512+j*32+row%32]=(unsigned char)(int8_t)q;
                }
            }
        }
    }
    return pack;
}
