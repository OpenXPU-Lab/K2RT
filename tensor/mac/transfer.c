/* Transfer-only program. No registration, setter, launch or dispatch API. */
#include "kl1.h"
#include "k2rt_buffer.h"
#include "mac_image.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static const uint64_t lengths[]={4096,16384,8192,32768};
enum { GUARD=64, TOTAL=61952 };
_Static_assert(sizeof(mac_image)==4096,"image capacity");
static uint8_t data[TOTAL],actual[TOTAL];
static void init(void) {
    unsigned offset=0;
    for (unsigned i=0;i<4;i++) {
        uint8_t *payload=data+offset+GUARD;
        memset(payload-GUARD,0xa0+i,GUARD);
        if (!i) memcpy(payload,mac_image,sizeof(mac_image));
        else if (i==3) memset(payload,0xcc,lengths[i]);
        else for (unsigned j=0;j<lengths[i]/2;j++) {
            int16_t v=(int)((i==1?j:j*13+7)%255)-127;
            memcpy(payload+2*j,&v,sizeof(v));
        }
        memset(payload+lengths[i],0x50+i,GUARD);
        offset+=lengths[i]+2*GUARD;
    }
    for (unsigned k=0;k<TOTAL;k++) actual[k]=(uint8_t)~data[k];
}
static int check_copy(k2rt_buffer_api_v1 *api,k2rt_context *o) {
    uint64_t start[4]={0},offset=0;
    for (unsigned i=0;i<4;i++) {
        uint64_t n=lengths[i]+2*GUARD,id=0;
        int rc=api->alloc(o,n,&id);
        if (!rc) rc=api->view(o,id,0,n,&start[i]);
        if (rc) return rc;
        if (!start[i] || start[i]%64 || start[i]>UINT64_MAX-n ||
            (start[i]&UINT32_MAX)+n>(UINT64_C(1)<<32)) return K2RT_INVALID;
        for (unsigned j=0;j<i;j++)
            if (start[i]+n>start[j] && start[j]+lengths[j]+2*GUARD>start[i]) return K2RT_INVALID;
        rc=api->upload(o,id,0,data+offset,n);
        if (!rc) rc=api->download(o,id,0,actual+offset,n);
        if (rc) return rc;
        if (memcmp(data+offset,actual+offset,n)) return K2RT_FAILED;
        printf("slot=%u base=0x%" PRIx64 " payload=0x%" PRIx64 " bytes=%" PRIu64
               " physical=%" PRIu64 " equal=1\n",i,start[i],start[i]+GUARD,lengths[i],n);
        offset+=n;
    }
    return offset==TOTAL ? 0 : K2RT_FAILED;
}
int main(int argc,char **argv) {
    if (argc!=2 || strcmp(argv[1],"--transfer-only")) return 2;
    if (strcmp(mac_entry,"_Z20cdnn_mac_int16_pipe2PfPKsS1_iiiiiii")) return 2;
    for (unsigned i=4056;i<4096;i++) if (mac_image[i]) return 2;
    init();
    k2rt_buffer_api_v1 api={0};
    k2rt_request req={1,0,0,0,sizeof(api)};
    uint32_t written=0;
    if (k2rt_buffer_get_api(&req,&api,&written) || written!=sizeof(api) || api.major!=1 || api.minor) return 3;
    k2rt_context *owner=NULL;
    int rc=k2rt_kl1_open_buffers(&owner);
    if (rc || !owner) return 3;
    rc=check_copy(&api,owner);
    k2rt_state_v1 state={0};
    int close=api.close(&owner,&state);
    if (rc || close || owner || !state.consumed || state.channel || state.release_error || state.release_mask || state.primary) {
        fprintf(stderr,"copy=%d close=%d consumed=%u channel=%u sdk=%d release=%d\n",rc,close,state.consumed,
                state.channel,state.primary,state.release_error);
        return 4;
    }
    FILE *f=fopen("roundtrip.bin","wbx");
    if (!f) return 5;
    int error=fwrite(actual,1,TOTAL,f)!=TOTAL;
    if (fclose(f) || error) return 5;
    puts("PASS sdnn-transfer pd=1 code_first=1 guards=64 allocations=4 H2D=61952 D2H=61952 frees=4 binds=0 launches=0");
    return 0;
}
