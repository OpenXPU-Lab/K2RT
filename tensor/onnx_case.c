#include "matmul_integer.h"
#include "onnx/fixture.h"
#include <stdio.h>
#include <string.h>

int main(int argc,char **argv) {
    if (argc!=3 || (strcmp(argv[1],"native") && strcmp(argv[1],"hal"))) {
        fprintf(stderr,"usage: k2rt-matmul-test native|hal output.bin\n");
        return 2;
    }
    int32_t y[8]={0};
    uint32_t calls=0;
    int rc=k2rt_matmul_integer(!strcmp(argv[1],"hal"),4,3,2,
        K2RT_U8,a,sizeof(a),az[0],K2RT_U8,b,sizeof(b),bz[0],y,sizeof(y),&calls);
    if (rc) { fprintf(stderr,"status=%d completed=%u\n",rc,calls); return 3; }
    FILE *f=fopen(argv[2],"wbx");
    if (!f) return 4;
    size_t written=fwrite(y,1,sizeof(y),f);
    if (fclose(f) || written!=sizeof(y)) return 4;
    if (calls!=4 || memcmp(y,expected,sizeof(y))) return 5;
    printf("test_matmulinteger route=%s M=4 K=3 N=2 a_zp=%u b_zp=%u graphs=%u words=8 exact=1\n",
           argv[1],(unsigned)az[0],(unsigned)bz[0],calls);
    return 0;
}
