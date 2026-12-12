#include "v03.h"
#include "../../../runtime/admission/image_admission.h"
#include <stdlib.h>

enum { MAX_PLAN_BYTES=16*1024*1024, MAX_COMMANDS=65536 };

struct k2rt_v03_plan {
    k2rt_v03_arenas arenas;
    k2rt_v03_command *commands;
    uint32_t count;
};

#define ENTRY(name,p,s) {"k2rt_v03_" #name,p,s,2*p+s}
static const k2rt_v03_entry entries[K2RT_V03_ENTRIES]={
    [K2RT_V03_RMS]=ENTRY(rms,3,1),
    [K2RT_V03_ADD]=ENTRY(add,3,1),
    [K2RT_V03_SILU_MUL]=ENTRY(silu_mul,3,1),
    [K2RT_V03_ROPE_Q]=ENTRY(rope_q,3,1),
    [K2RT_V03_ROPE_K_APPEND]=ENTRY(rope_k_append,4,2),
    [K2RT_V03_CACHE_APPEND]=ENTRY(cache_append,3,2),
    [K2RT_V03_ATTENTION_SCORES]=ENTRY(attention_scores,3,2),
    [K2RT_V03_CAUSAL_SOFTMAX]=ENTRY(causal_softmax,2,2),
    [K2RT_V03_ATTENTION_VALUES]=ENTRY(attention_values,3,2),
    [K2RT_V03_EMBED_Q8]=ENTRY(embed_q8,3,3),
    [K2RT_V03_GEMV_Q8]=ENTRY(gemv_q8,3,3),
    [K2RT_V03_GEMM_Q8]=ENTRY(gemm_q8,3,3),
};
#undef ENTRY

const k2rt_v03_entry *k2rt_v03_entry_info(uint32_t id) {
    return id<K2RT_V03_ENTRIES ? &entries[id] : NULL;
}

int k2rt_v03_range_fits(const uint64_t arenas[K2RT_V03_ARENAS],k2rt_v03_range r) {
    return r.arena<K2RT_V03_ARENAS && r.bytes && r.bytes<=arenas[r.arena] &&
           r.offset<=arenas[r.arena]-r.bytes;
}

static bool overlap(k2rt_v03_range a,k2rt_v03_range b) {
    return a.arena==b.arena && a.offset<b.offset+b.bytes && b.offset<a.offset+a.bytes;
}

static bool q8_spans(uint32_t id,const uint32_t shape[3],uint64_t bytes[4]) {
    const uint64_t n=shape[0],k=shape[1],t=shape[2];
    const bool embed=id==K2RT_V03_EMBED_Q8;
    if (t<1 || t>28 || (id==K2RT_V03_GEMV_Q8 && t!=1) ||
        (id==K2RT_V03_GEMM_Q8 && t==1)) return false;
    if (embed ? !(n==130560 && k==2048) :
        !((k==2048 && (n==256 || n==2048 || n==6144 || n==130560)) ||
          (k==6144 && n==2048))) return false;
    bytes[0]=n*(k/32)*34;
    bytes[1]=embed ? (4*t+63)&~UINT64_C(63) : 4*t*k;
    bytes[2]=4*t*(embed ? k : n);
    return true;
}

static bool required_spans(uint32_t id,const uint32_t shape[3],uint64_t bytes[4]) {
    if (id>=K2RT_V03_EMBED_Q8) return q8_spans(id,shape,bytes);
    const uint64_t t=shape[0],p=shape[1],length=p+t;
    if (t<1 || t>28 || length>131072) return false;
    const uint64_t model=8192*t, qkv=1024*t, state=1024*length;
    const uint64_t rope=512*t, scores=64*16*t*((length+15)/16);
    switch (id) {
    case K2RT_V03_RMS:
        bytes[0]=model; bytes[1]=8192; bytes[2]=model; break;
    case K2RT_V03_ADD:
        bytes[0]=bytes[1]=bytes[2]=model; break;
    case K2RT_V03_SILU_MUL:
        bytes[0]=bytes[1]=bytes[2]=24576*t; break;
    case K2RT_V03_ROPE_Q:
        bytes[0]=model; bytes[1]=rope; bytes[2]=model; break;
    case K2RT_V03_ROPE_K_APPEND:
        bytes[0]=1024*p; bytes[1]=qkv; bytes[2]=rope; bytes[3]=state; break;
    case K2RT_V03_CACHE_APPEND:
        bytes[0]=1024*p; bytes[1]=qkv; bytes[2]=state; break;
    case K2RT_V03_ATTENTION_SCORES:
        bytes[0]=model; bytes[1]=state; bytes[2]=scores; break;
    case K2RT_V03_CAUSAL_SOFTMAX:
        bytes[0]=bytes[1]=scores; break;
    case K2RT_V03_ATTENTION_VALUES:
        bytes[0]=scores; bytes[1]=state; bytes[2]=model; break;
    default: return false;
    }
    return true;
}

static bool valid_kernel(const uint64_t *arenas,const k2rt_v03_command *cmd) {
    uint32_t id=cmd->kernel.entry;
    const k2rt_v03_entry *e=k2rt_v03_entry_info(id);
    uint64_t required[4]={0};
    if (!e || !required_spans(id,cmd->kernel.scalars,required)) return false;
    for (uint32_t i=e->scalars;i<3;i++)
        if (cmd->kernel.scalars[i]) return false;
    const k2rt_v03_range *ptr=cmd->kernel.ptrs;
    for (uint32_t i=0;i<e->pointers;i++)
        if (!k2rt_v03_range_fits(arenas,ptr[i]) || ptr[i].bytes<required[i] ||
            ptr[i].offset%64) return false;
    for (uint32_t i=e->pointers;i<4;i++)
        if (ptr[i].arena || ptr[i].offset || ptr[i].bytes) return false;
    const k2rt_v03_range dst=ptr[e->pointers-1];
    const bool append=id==K2RT_V03_ROPE_K_APPEND || id==K2RT_V03_CACHE_APPEND;
    if (dst.arena==K2RT_V03_CONST ||
        ((dst.arena==K2RT_V03_HISTORY)!=append)) return false;
    if (append && (ptr[0].arena!=dst.arena || ptr[0].offset!=dst.offset))
        return false;
    if ((id==K2RT_V03_RMS && ptr[1].arena!=K2RT_V03_CONST) ||
        (id>=K2RT_V03_EMBED_Q8 && ptr[0].arena!=K2RT_V03_CONST)) return false;
    for (uint32_t i=append?1u:0u;i+1<e->pointers;i++)
        if (overlap(dst,ptr[i])) return false;
    return true;
}

k2rt_status k2rt_v03_plan_check(const k2rt_v03_arenas arenas,const k2rt_v03_command *cmds,
                              uint32_t count,uint32_t *bad) {
    if (bad) *bad=UINT32_MAX;
    if (!arenas || !cmds || !count || count>MAX_COMMANDS) return K2RT_INVALID;
    for (uint32_t pd=0;pd<K2RT_V03_PDS;pd++)
        for (uint32_t id=0;id<K2RT_V03_ARENAS;id++)
            if (arenas[pd][id]>(UINT64_C(1)<<32)) return K2RT_INVALID;
    for (uint32_t i=0;i<count;i++) {
        const k2rt_v03_command *cmd=&cmds[i];
        bool valid=cmd->pd<K2RT_V03_PDS;
        if (valid && cmd->kind==K2RT_V03_KERNEL) {
            valid=valid_kernel(arenas[cmd->pd],cmd);
        } else if (valid && cmd->kind==K2RT_V03_COPY) {
            const uint32_t dst_pd=cmd->copy.dst_pd;
            const k2rt_v03_range a=cmd->copy.src,b=cmd->copy.dst;
            valid=dst_pd<K2RT_V03_PDS && a.bytes==b.bytes &&
                  k2rt_v03_range_fits(arenas[cmd->pd],a) &&
                  k2rt_v03_range_fits(arenas[dst_pd],b) &&
                  b.arena!=K2RT_V03_CONST && b.arena!=K2RT_V03_HISTORY &&
                  (cmd->pd!=dst_pd || !overlap(a,b));
        } else {
            valid=valid && cmd->kind==K2RT_V03_FENCE && !cmd->pd;
        }
        if (!valid) {
            if (bad) *bad=i;
            return K2RT_INVALID;
        }
    }
    return K2RT_OK;
}

/* Split exact ASCII fields with no shell, locale conversion or escape syntax. */
static char *field(char **next,char sep) {
    char *p=*next;
    if (p) {
        *next=strchr(p,sep);
        if (*next) *(*next)++='\0';
    }
    return p;
}

static bool number(const char *p,uint64_t max,uint64_t *out) {
    if (!p || !*p) return false;
    uint64_t n=0;
    for (;*p;p++) {
        if (*p<'0' || *p>'9') return false;
        const unsigned digit=(unsigned)(*p-'0');
        if (n>max/10 || (n==max/10 && digit>max%10)) return false;
        n=10*n+digit;
    }
    *out=n;
    return true;
}

static bool u32_field(char **tail,char sep,uint32_t max,uint32_t *out) {
    uint64_t n=0;
    if (!number(field(tail,sep),max,&n)) return false;
    *out=(uint32_t)n;
    return true;
}

static bool decode_kernel(char *tail,k2rt_v03_command *cmd) {
    const char *name=NULL;
    if (!u32_field(&tail,'\t',K2RT_V03_PDS-1,&cmd->pd) ||
        !(name=field(&tail,'\t'))) return false;
    uint32_t id=0;
    while (id<K2RT_V03_ENTRIES && strcmp(entries[id].symbol,name)) id++;
    if (id==K2RT_V03_ENTRIES) return false;
    cmd->kernel.entry=id;
    for (uint32_t i=0;i<entries[id].pointers;i++) {
        char *arg=field(&tail,'\t');
        k2rt_v03_range *r=&cmd->kernel.ptrs[i];
        if (!arg || strncmp(arg,"P:",2)) return false;
        arg+=2;
        if (!u32_field(&arg,':',K2RT_V03_ARENAS-1,&r->arena) ||
            !number(field(&arg,':'),UINT64_MAX,&r->offset) ||
            !number(field(&arg,':'),UINT64_MAX,&r->bytes) || arg) return false;
    }
    for (uint32_t i=0;i<entries[id].scalars;i++) {
        char *arg=field(&tail,'\t');
        uint64_t value=0;
        if (!arg || strncmp(arg,"U:",2) || !number(arg+2,UINT32_MAX,&value)) return false;
        cmd->kernel.scalars[i]=(uint32_t)value;
    }
    return !tail;
}

static bool decode_copy(char *tail,k2rt_v03_command *cmd) {
    k2rt_v03_range a={0},b={0};
    if (!u32_field(&tail,'\t',K2RT_V03_PDS-1,&cmd->pd) ||
        !u32_field(&tail,'\t',K2RT_V03_ARENAS-1,&a.arena) ||
        !number(field(&tail,'\t'),UINT64_MAX,&a.offset) ||
        !u32_field(&tail,'\t',K2RT_V03_PDS-1,&cmd->copy.dst_pd) ||
        !u32_field(&tail,'\t',K2RT_V03_ARENAS-1,&b.arena) ||
        !number(field(&tail,'\t'),UINT64_MAX,&b.offset) ||
        !number(field(&tail,'\t'),UINT64_MAX,&a.bytes) || tail) return false;
    b.bytes=a.bytes;
    cmd->copy.src=a;
    cmd->copy.dst=b;
    return true;
}

k2rt_status k2rt_v03_plan_decode(const char *tsv,size_t bytes,const char *sha,
                               k2rt_v03_plan **out) {
    if (!out || *out || !tsv || !bytes || bytes>MAX_PLAN_BYTES) return K2RT_INVALID;
    if (!image_hash_matches_with((const unsigned char*)tsv,bytes,sha,SHA256))
        return K2RT_FAILED;
    uint32_t lines=0;
    for (size_t i=0;i<bytes;i++) {
        unsigned char c=(unsigned char)tsv[i];
        if (c=='\n') lines++;
        else if (c!='\t' && (c<32 || c>126)) return K2RT_INVALID;
    }
    if (tsv[bytes-1]!='\n' || !lines || lines>MAX_COMMANDS)
        return K2RT_INVALID;
    char *copy=malloc(bytes+1);
    k2rt_v03_plan *p=calloc(1,sizeof(*p));
    if (p) p->commands=calloc(lines,sizeof(*p->commands));
    if (!copy || !p || !p->commands) {
        free(copy);
        k2rt_v03_plan_free(p);
        return K2RT_NOMEM;
    }
    memcpy(copy,tsv,bytes);
    copy[bytes]=0;
    char *tail=copy;
    char *line=field(&tail,'\n');
    int rc=K2RT_VERSION;
    if (strcmp(line,"K2RT-V03-PLAN\t1")) goto done;
    rc=K2RT_INVALID;
    while (tail && *tail) {
        line=field(&tail,'\n');
        const char *kind=field(&line,'\t');
        if (!strcmp(kind,"A")) {
            uint32_t pd=0,arena=0;
            uint64_t size=0;
            if (p->count || !u32_field(&line,'\t',K2RT_V03_PDS-1,&pd) ||
                !u32_field(&line,'\t',K2RT_V03_ARENAS-1,&arena) ||
                !number(field(&line,'\t'),UINT64_MAX,&size) || line || !size ||
                p->arenas[pd][arena]) goto done;
            p->arenas[pd][arena]=size;
            continue;
        }
        k2rt_v03_command *cmd=&p->commands[p->count];
        if (!strcmp(kind,"K")) {
            cmd->kind=K2RT_V03_KERNEL;
            if (!decode_kernel(line,cmd)) goto done;
        } else if (!strcmp(kind,"C")) {
            cmd->kind=K2RT_V03_COPY;
            if (!decode_copy(line,cmd)) goto done;
        } else if (!strcmp(kind,"F") && !line) {
            cmd->kind=K2RT_V03_FENCE;
        } else {
            goto done;
        }
        p->count++;
    }
    rc=k2rt_v03_plan_check(p->arenas,p->commands,p->count,NULL);
done:
    free(copy);
    if (rc) k2rt_v03_plan_free(p);
    else *out=p;
    return rc;
}

const k2rt_v03_command *k2rt_v03_plan_commands(const k2rt_v03_plan *p,uint32_t *count) {
    if (!p || !count) return NULL;
    *count=p->count;
    return p->commands;
}

const k2rt_v03_arenas *k2rt_v03_plan_arenas(const k2rt_v03_plan *p) {
    return p ? &p->arenas : NULL;
}

void k2rt_v03_plan_free(k2rt_v03_plan *p) {
    if (p) free(p->commands);
    free(p);
}
