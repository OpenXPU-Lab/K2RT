#ifndef K2RT_IMAGE_ADMISSION_H
#define K2RT_IMAGE_ADMISSION_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Internal contract for an already reviewed build. The application supplies
 * the actual dispatch route and byte buffer, never its own expected digests. */
enum image_origin { IMAGE_EXTERNAL = 1, IMAGE_EMBEDDED, IMAGE_GENERATED };
enum image_use { IMAGE_BIND_ONLY = 1, IMAGE_DISPATCH = 2 };

struct image_route {
    enum image_origin origin;
    const char *entry, *phase;
    uint32_t stage, pd, pci, rows, k, m, experts;
    uint32_t clusters, cores, words, pc;
};

struct image_policy {
    struct image_route route;
    unsigned uses;
    size_t payload, extent;
    const char *payload_sha, *extent_sha;
};

/* Same libcrypto entry used by the surrounding host application. */
#ifdef __cplusplus
extern "C" {
#endif
extern unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
#ifdef __cplusplus
}
#endif
typedef unsigned char *(*image_sha256_fn)(const unsigned char *,size_t,unsigned char *);

static inline int image_hash_matches_with(const unsigned char *bytes,size_t length,const char *sha,
                                          image_sha256_fn hash) {
    static const char hex[]="0123456789abcdef";
    unsigned char digest[32];
    if (!bytes || !sha || !hash || strlen(sha)!=64 || !hash(bytes,length,digest)) return 0;
    for (unsigned i=0;i<32;i++)
        if (sha[2*i]!=hex[digest[i]>>4] || sha[2*i+1]!=hex[digest[i]&15]) return 0;
    return 1;
}

static inline int image_route_matches(const struct image_policy *policy,const struct image_route *actual,
                                      enum image_use use) {
    if (!policy || !actual || !actual->entry || !actual->phase ||
        (use!=IMAGE_BIND_ONLY && use!=IMAGE_DISPATCH) || !(policy->uses&use)) return 0;
    const struct image_route *known=&policy->route;
    return actual->origin==known->origin && !strcmp(actual->entry,known->entry) &&
           !strcmp(actual->phase,known->phase) && actual->stage==known->stage &&
           actual->pd==known->pd && actual->pci==known->pci && actual->rows==known->rows &&
           actual->k==known->k && actual->m==known->m && actual->experts==known->experts &&
           actual->clusters==known->clusters && actual->cores==known->cores &&
           actual->words==known->words && actual->pc==known->pc;
}

static inline int image_admits_with(const struct image_policy *policy,const struct image_route *actual,
                                    enum image_use use,const unsigned char *bytes,size_t size,size_t extent,
                                    image_sha256_fn hash) {
    return size && extent>=size && image_route_matches(policy,actual,use) && size==policy->payload &&
           extent==policy->extent && image_hash_matches_with(bytes,size,policy->payload_sha,hash) &&
           image_hash_matches_with(bytes,extent,policy->extent_sha,hash);
}

static inline int image_admits(const struct image_policy *policy,const struct image_route *actual,
                               enum image_use use,const unsigned char *bytes,size_t size,size_t extent) {
    return image_admits_with(policy,actual,use,bytes,size,extent,SHA256);
}
#endif
