/* Enabled only in the isolated live diagnostic build. No retries, no fallback.
 * The child pins all three graph files before the first call into the SDK.
 * Only the bytes actually returned in y.bin are published to the GGML dst. */
#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static uint64_t iq2_clock(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) abort();
    return (uint64_t)ts.tv_sec*1000000000u + (uint64_t)ts.tv_nsec;
}
static void iq2_attach_once(const float *oracle, void *dst) {
    static int called;
    if (called++ || !dst || !oracle || !access("y.bin",F_OK) || !access("receipt.json",F_OK)) abort();
    char exe[]="./k2rt-iq2-full",run[]="run",kind[]="iq2full";
    char *args[]={exe,run,kind,NULL};
    char path[]="PATH=/usr/bin:/bin",lc[]="LC_ALL=C";
    const char *sdk_root = getenv("K2RT_SDK_ROOT");
    char ld[4096];
    if (!sdk_root || sdk_root[0] != '/') abort();
    const int ld_len = snprintf(ld, sizeof(ld), "LD_LIBRARY_PATH=%s/xre/so", sdk_root);
    if (ld_len < 0 || (size_t)ld_len >= sizeof(ld)) abort();
    char *env[]={path,lc,ld,NULL};
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) ||
        posix_spawn_file_actions_addopen(&actions,1,"child.stdout",O_CREAT|O_EXCL|O_WRONLY,0600) ||
        posix_spawn_file_actions_addopen(&actions,2,"child.stderr",O_CREAT|O_EXCL|O_WRONLY,0600)) abort();
    pid_t child=0;
    uint64_t start=iq2_clock();
    int rc=posix_spawn(&child,exe,&actions,NULL,args,env);
    if (posix_spawn_file_actions_destroy(&actions) || rc || child<=0) abort();
    int status=0;
    pid_t done;
    do {
        done=waitpid(child,&status,0);
    } while (done==-1 && errno==EINTR);
    uint64_t end=iq2_clock();
    FILE *log=fopen("child.json","wx");
    if (!log || fprintf(log,"{\"parent\":%ld,\"child\":%ld,\"status\":%d,\"start_ns\":%llu,\"end_ns\":%llu}\n",
        (long)getpid(),(long)child,status,(unsigned long long)start,(unsigned long long)end)<=0 || fclose(log)) abort();
    if (done!=child || !WIFEXITED(status) || WEXITSTATUS(status)!=0) abort();
    unsigned char reply[65536];
    FILE *f=fopen("y.bin","rb");
    if (!f || fread(reply,1,sizeof(reply),f)!=sizeof(reply) ||
        fgetc(f)!=EOF || ferror(f) || fclose(f) || memcmp(reply,oracle,sizeof(reply))) abort();
    /* Force the actual child bytes through a fresh volatile read. */
    const volatile unsigned char *readback=reply;
    unsigned char *out=dst;
    for (size_t i=0;i<sizeof(reply);++i) out[i]=readback[i];
    f=fopen("published.bin","wbx");
    if (!f || fwrite(dst,1,sizeof(reply),f)!=sizeof(reply) || fclose(f)) abort();
}
#define IQ2_ATTACH(oracle,dst) iq2_attach_once((oracle),(dst))
