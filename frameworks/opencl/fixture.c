/* Only the 1x4x3 specialization. The inputs are data, never source code. */
#include "k2rt_opencl.h"
#include <stdio.h>
#include <string.h>

static int read_exact(const char *path,void *dst,size_t n) {
    FILE *f=fopen(path,"rb");
    if (!f) return 0;
    int ok=fread(dst,1,n,f)==n && fgetc(f)==EOF && !ferror(f);
    return !fclose(f) && ok;
}
int main(int argc,char **argv) {
    if (argc!=5 || (strcmp(argv[1],"native") && strcmp(argv[1],"hal"))) return 2;
    int8_t a[4],b[12];
    int32_t y[3];
    uint32_t done=0;
    const uint64_t global[]={3,1};
    if (!read_exact(argv[2],a,sizeof(a)) || !read_exact(argv[3],b,sizeof(b))) return 2;
    int rc=k2rt_opencl_mm(!strcmp(argv[1],"hal"),global,a,sizeof(a),b,sizeof(b),y,sizeof(y),&done);
    if (rc || done!=1) {
        fprintf(stderr,"OpenCL mm status=%d completed=%u\n",rc,done);
        return 1;
    }
    FILE *f=fopen(argv[4],"wbx");
    if (!f) return 2;
    int ok=fwrite(y,1,sizeof(y),f)==sizeof(y);
    if (fclose(f) || !ok) return 2;
    printf("K2RT_OPENCL route=%s shape=1x4x3 graphs=%u output=12\n",argv[1],done);
    return 0;
}
