/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
inline void _x256_vvmul_ls(const float *a,const float *b,float *c) {
    for(int i=0;i<8;++i)c[i]=a[i]*b[i];
}
inline void _x256_vvadd_ls(const float *a,const float *b,float *c) {
    for(int i=0;i<8;++i)c[i]=a[i]+b[i];
}
inline void _x256_svmul_ls(float a,const float *b,float *c) {
    for(int i=0;i<8;++i)c[i]=a*b[i];
}
