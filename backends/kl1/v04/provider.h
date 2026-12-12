#ifndef K2RT_KL1_V04_PROVIDER_H
#define K2RT_KL1_V04_PROVIDER_H

#include "k2rt.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All calls use the opening thread in an isolated, already admitted XRE
 * process. Handles are private to their session and physical domain. */
typedef struct k2rt_v04_session k2rt_v04_session;

enum { K2RT_V04_PDS = 2, K2RT_V04_ARGS = 16 };
enum { K2RT_V04_PTR = 1, K2RT_V04_U32, K2RT_V04_U64 };
enum {
    K2RT_V04_CHECK = 1, K2RT_V04_STREAM, K2RT_V04_ALLOC, K2RT_V04_UPLOAD,
    K2RT_V04_DOWNLOAD, K2RT_V04_BIND, K2RT_V04_CONFIG, K2RT_V04_SET_ARG,
    K2RT_V04_LAUNCH, K2RT_V04_WAIT, K2RT_V04_RELEASE
};

typedef struct {
    uint32_t pd;
    int32_t ordinal;
    uint64_t generation, pci, model;
} k2rt_v04_grant;

/* Image metadata comes from the window owner's independent admission. The
 * runtime checks the digest over the supplied bytes before any XRE action.
 * Kinds describe consecutive, 4-byte-aligned XRE argument words. */
typedef struct {
    const char *symbol, *sha256;
    uint32_t pc, clusters, cores, arg_count;
    uint8_t kinds[K2RT_V04_ARGS];
} k2rt_v04_image;

typedef struct {
    uint64_t value, offset, bytes;
    uint32_t kind, reserved;
} k2rt_v04_arg;

enum {
    K2RT_V04_GRAPH_LAUNCH = 1, K2RT_V04_GRAPH_MATRIX,
    K2RT_V04_GRAPH_COPY, K2RT_V04_GRAPH_WAIT, K2RT_V04_GRAPH_AUX = 7
};

/* AUX launches use a second stream on the same PD. An AUX graph admits only
 * launches and a suffix of one wait per active PD. Main and AUX ranges on
 * a PD must be disjoint and the active PDs must be idle before execution.
 * The provider owns
 * the prepared graph. Releasing an allocation or closing its session
 * invalidates the graph ID. No device address crosses this ABI. */
typedef struct {
    uint32_t kind, pd, dst_pd, arg_count;
    uint64_t id, offset, dst_id, dst_offset, bytes;
    k2rt_v04_arg args[K2RT_V04_ARGS];
} k2rt_v04_graph_command;

typedef struct {
    uint64_t h2d_bytes, d2h_bytes, copy_bytes, code_h2d_bytes, code_d2h_bytes;
    uint64_t allocations, releases, bindings, launch_attempts, launches, waits;
    uint64_t alloc_ns, upload_ns, download_ns, bind_ns, launch_ns, wait_ns;
    uint32_t pd_mask, pending_mask, ambiguous_mask, pinned_mask, failed, closing, pd, operation;
    int32_t status, sdk, release_status, release_sdk;
} k2rt_v04_report;

/* PD and ordinal must each be distinct. Multiple ordinals may share a PCI
 * identity. Every allocation base is checked for 64-byte alignment by Rust.
 * An SDK failure may return a non-null failed session for report and close.
 * The caller supplies zero-initialized destination handles to open and bind.
 * Set K2RT_V04_RESIDENT_IMAGES=1 before the first open for process-lifetime
 * registration reuse, on one thread and one fixed set of grants. Each PD can
 * retain 32 distinct symbols totaling at most 16 MiB of padded code. An SDK
 * fault blocks further reuse. A clean close permits another sequential open. */
k2rt_status k2rt_v04_open(const k2rt_v04_grant*, size_t count, k2rt_v04_session**);
k2rt_status k2rt_v04_alloc(k2rt_v04_session*, uint32_t pd, uint64_t bytes, uint64_t *id);
k2rt_status k2rt_v04_release(k2rt_v04_session*, uint32_t pd, uint64_t *id);
k2rt_status k2rt_v04_upload(k2rt_v04_session*, uint32_t pd, uint64_t id, uint64_t offset,
                            const void*, uint64_t bytes);
k2rt_status k2rt_v04_download(k2rt_v04_session*, uint32_t pd, uint64_t id, uint64_t offset,
                              void*, uint64_t bytes);
k2rt_status k2rt_v04_copy(k2rt_v04_session*, uint32_t src_pd, uint64_t src_id, uint64_t src_offset,
                          uint32_t dst_pd, uint64_t dst_id, uint64_t dst_offset, uint64_t bytes);
k2rt_status k2rt_v04_bind(k2rt_v04_session*, uint32_t pd, const k2rt_v04_image*,
                          const void *image, size_t bytes, uint64_t *kernel_id);
/* An SDNN-enabled build exposes this bind. Set K2RT_V04_ENABLE_SDNN=1 before
 * the first open to select SDNN. Also set K2RT_V04_MIXED_ENGINES=1 and
 * K2RT_V04_RESIDENT_IMAGES=1 to admit both bind paths on each owner's stream.
 * In mixed mode a symbol identifies the same engine and image across PDs.
 * Registration mode cannot change after the first admitted open. */
k2rt_status k2rt_v04_bind_sd(k2rt_v04_session*, uint32_t pd, const k2rt_v04_image*,
                             const void *image, size_t bytes, uint64_t *kernel_id);
/* Validates the exact physical argument spans without invoking the SDK. */
k2rt_status k2rt_v04_validate_launch(k2rt_v04_session*, uint32_t pd, uint64_t kernel_id,
                                     const k2rt_v04_arg*, size_t count);
k2rt_status k2rt_v04_launch(k2rt_v04_session*, uint32_t pd, uint64_t kernel_id,
                            const k2rt_v04_arg*, size_t count);
k2rt_status k2rt_v04_wait(k2rt_v04_session*, uint32_t pd);
/* Both graph calls set failed_index to SIZE_MAX unless a command failed.
 * Execution stops immediately at that command. Pending work remains in
 * the provider and is drained through the existing wait API. */
k2rt_status k2rt_v04_graph_prepare(k2rt_v04_session*, const k2rt_v04_graph_command*,
                                   size_t count, uint64_t *id, size_t *failed_index);
k2rt_status k2rt_v04_graph_execute(k2rt_v04_session*, uint64_t id, size_t *failed_index);
/* Synchronous prevalidated graph cycle. All descriptors and buffers must
 * remain valid and stable until return. The first inputs entries upload.
 * Remaining entries name writable host memory. Descriptors, failed_index
 * and output ranges must be mutually disjoint. Discard outputs on failure.
 * Only independent local streams ending in waits are accepted. */
typedef struct {
    uint32_t pd, reserved;
    uint64_t id, offset, bytes;
    void *host;
} k2rt_v04_io;
k2rt_status k2rt_v04_graph_cycle(k2rt_v04_session*, uint64_t id, const k2rt_v04_io*,
                                 size_t count, size_t inputs, size_t *failed_index);
k2rt_status k2rt_v04_report_state(k2rt_v04_session*, k2rt_v04_report*);
/* Pending compute can be drained with wait even after a sticky fault or
 * retained close. Missing SDK function retirement or uncertain SDK ownership
 * retains the affected owner. In resident mode, a successful close destroys
 * the model-data owners and returns null; pinned_mask still identifies
 * process-owned images and their original streams. Set
 * K2RT_V04_RESIDENT_TRACE=1 to report retained and released resource counts. */
k2rt_status k2rt_v04_close(k2rt_v04_session**);
/* Optional v1.1. One owned scratch arena per session/domain, no automatic retry. */
k2rt_status k2rt_v04_workspace_budget(k2rt_v04_session*, uint32_t pd, uint64_t *bytes);
k2rt_status k2rt_v04_workspace_alloc(k2rt_v04_session*, uint32_t pd, uint64_t bytes, uint64_t *id);

#ifdef __cplusplus
}
#endif
#endif
