#include "full.h"
int main(int argc,char **argv) {
    (void)argv;
    if(argc!=1 || pa_full_open(0)) return 1;
    return pa_full_close(0)!=0;
}
