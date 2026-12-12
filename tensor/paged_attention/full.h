#pragma once
#ifdef __cplusplus
extern "C" {
#endif
int pa_full_open(int run);
int pa_full_close(int failed);
int pa_full_write(unsigned layer,unsigned offset,const unsigned char *src,unsigned n);
int pa_full_run(unsigned layer,const unsigned char *req,unsigned bytes,float *dst,unsigned words);
#ifdef __cplusplus
}
#endif
