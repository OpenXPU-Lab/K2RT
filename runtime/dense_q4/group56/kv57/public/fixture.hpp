// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <iostream>
namespace kv57 {
using Byte=unsigned char;
using Bytes=std::vector<Byte>;
struct Shape { int s,m,h,f16,kind; };
// F16/F32 one-query rollback; leading holes; query union; fully blocked;
// 32-head 1024; largest S. Rows are dense with optional mask pitch padding.
constexpr Shape shapes[]={
    {512,1,2,1,0},{512,1,2,0,0},{512,64,2,1,1},{512,64,2,0,1},
    {256,17,2,1,2},{256,17,2,0,2},{32,1,2,1,3},{32,1,2,0,3},
    {1024,1,32,1,4},{1024,64,32,0,4},{16384,128,2,1,5},{16384,128,2,0,5},
    {32,2,2,1,6},{32,2,2,0,6}};
inline void need(bool b){if(!b)throw std::runtime_error("kv57 mismatch");}
inline uint32_t as_word(float f){uint32_t z;std::memcpy(&z,&f,4);return z;}
inline uint32_t oracle(uint32_t bits){
    need(bits<31744);
    int e=bits/1024,frac=bits%1024;
    return as_word(std::ldexp(float(frac+(e?1024:0)),e?e-25:-24));
}
struct Case {
    static constexpr int d=128;
    static constexpr size_t offset=256;
    static constexpr size_t peak=1536;
    static constexpr size_t out_bytes=2816;
    Shape a;
    int ks,kh,vs,vh,ms;
    size_t ko,vo,mo;
    Bytes x,y,expect;
    std::vector<bool> seen;
    uint32_t maxk=0,maxv=0;
    static bool visible(const Shape& t,int q,int row) {
        switch(t.kind){
            case 0:return row<17;
            case 1:return row==t.s-1-q*3 || row==q || (row%83==0);
            case 2:return row==t.s-1 || row==3*q+2;
            case 3:return false;
            case 4:return row==q+19 || row==0 || row==t.s-3;
            case 5:return row==(q*131)%t.s || row==t.s-1-q;
            default:return row==1;
        }
    }
    explicit Case(Shape t,bool clean=false):a(t),ks(2*d*t.h),kh(2*d),
      vs((t.kind%2)?2*d:ks),vh((t.kind%2)?2*d*t.s:kh),
      ms(t.s*(t.f16?2:4)+(t.kind==2?64:0)),ko(256),
      vo(ko+size_t(ks)*t.s+512),mo(vo+size_t(ks)*t.s+512),
      x(mo+size_t(ms)*t.m+256,0xad),y(out_bytes,0xc5),expect(y),seen(t.s,false){
        for(int q=0;q<t.m;++q)for(int r=0;r<t.s;++r){
            bool vis=visible(t,q,r);
            seen[r]=seen[r]||vis;
            uint32_t u=t.f16?0xfc00u:0xff800000u;
            if(vis)u=((r+q)%3==0)?0:((r+q)%3==1?(t.f16?0x8000u:0x80000000u):(t.f16?0xbbffu:0xbfe00000u));
            const int b=t.f16?2:4;
            std::memcpy(x.data()+mo+ms*q+r*b,&u,b);
        }
        uint32_t part[128]={};
        for(int r=0;r<t.s;++r)for(int h=0;h<t.h;++h)for(int j=0;j<d;++j){
            uint16_t k=uint16_t(1+(17*r+11*h+7*j)%0x4600);
            uint16_t v=uint16_t(2+(19*r+29*h+5*j)%0x4300);
            if(t.kind==6){k=1;v=1023;}
            if(t.kind==1 && r==0 && h==t.h-1 && j==127)k=0x7123;
            if(t.kind==2 && r==t.s-1 && h==t.h-1 && j==127)v=0x7bfe;
            if(!seen[r]){k=clean?0:0x7bff;v=clean?0:0x7bff;}
            if(j==0){k=0;v=0x8000;}
            if((j+h)%2)k|=0x8000;
            if(j%3)v|=0x8000;
            std::memcpy(x.data()+ko+ks*r+kh*h+2*j,&k,2);
            std::memcpy(x.data()+vo+vs*r+vh*h+2*j,&v,2);
            if(seen[r]){
                unsigned i=(r/4)%64;
                part[i]=std::max(part[i],k&32767u);
                part[i+64]=std::max(part[i+64],v&32767u);
                maxk=std::max(maxk,k&32767u);maxv=std::max(maxv,v&32767u);
            }
        }
        std::memcpy(expect.data()+offset,part,512);
        for(unsigned w=0;w<2;++w){
            uint32_t z=w?maxv:maxk,values[8]={oracle(z)};
            std::memcpy(expect.data()+offset+512+256*w,&z,4);
            std::memcpy(expect.data()+peak+256*w,values,32);
        }
    }
};
}
