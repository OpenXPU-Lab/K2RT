/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <inttypes.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>

/* Experimental same-process graph edge. The root window owns the socket,
 * route flags and kernel log cursor. The public buffer ABI is unchanged. */
static void graph_bridge_count(k2rt_v04_session *s, uint64_t bytes) {
    if (s->direct_requested) {
        ++s->bridge_calls;
        s->bridge_bytes += bytes;
    }
}

/* Exposed only by the controller's separately versioned private linker map. */
k2rt_status k2rt_v04_direct15_state(k2rt_v04_session *s, uint64_t *values, size_t count) {
    const int rc = check_session(s, false);
    if (rc) return rc;
    if (!values || count != 5) return K2RT_INVALID;
    values[0] = s->direct_calls;
    values[1] = s->direct_bytes;
    values[2] = s->direct_api_ns;
    values[3] = s->bridge_calls;
    values[4] = s->bridge_bytes;
    return 0;
}

static void direct_close(k2rt_v04_session *s) {
    if (s->direct_socket != -1) close(s->direct_socket);
    if (s->direct_requested) {
        fprintf(stderr, "{\"event\":\"v04_graph_direct\",\"direct_calls\":%" PRIu64
                ",\"direct_bytes\":%" PRIu64 ",\"direct_api_ns\":%" PRIu64
                ",\"bridge_calls\":%" PRIu64 ",\"bridge_bytes\":%" PRIu64 "}\n",
                s->direct_calls, s->direct_bytes, s->direct_api_ns, s->bridge_calls, s->bridge_bytes);
    }
}

static int connect_direct_window(k2rt_v04_session *s) {
    if (s->direct_socket != -1) return 0;
    const char *path = getenv("K2RT_V04_DIRECT_SOCKET");
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    if (!path || *path != '/' || snprintf(address.sun_path, sizeof(address.sun_path), "%s", path)
        >= (int)sizeof(address.sun_path)) return K2RT_OWNER;
    const int endpoint = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (endpoint < 0) return K2RT_OWNER;
    struct ucred peer;
    socklen_t peer_bytes = sizeof(peer);
    const struct timeval timeout = {.tv_sec = 10};
    if (setsockopt(endpoint, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
        setsockopt(endpoint, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
        connect(endpoint, (struct sockaddr *)&address, sizeof(address)) ||
        getsockopt(endpoint, SOL_SOCKET, SO_PEERCRED, &peer, &peer_bytes) ||
        peer_bytes != sizeof(peer) || peer.uid != 0) {
        close(endpoint);
        return K2RT_OWNER;
    }
    s->direct_socket = endpoint;
    return 0;
}

static ssize_t direct_message(int endpoint, const char *request, size_t bytes, char *response, size_t capacity) {
    ssize_t sent, received;
    do sent = send(endpoint, request, bytes, MSG_NOSIGNAL); while (sent < 0 && errno == EINTR);
    if (sent < 0 || (size_t)sent != bytes) return -1;
    do received = recv(endpoint, response, capacity, MSG_TRUNC); while (received < 0 && errno == EINTR);
    return received < 0 || (size_t)received >= capacity ? -1 : received;
}

static bool exchange_direct(int endpoint, const char *request, size_t bytes, const char *expected) {
    char response[48];
    const ssize_t received = direct_message(endpoint, request, bytes, response, sizeof(response));
    return received >= 0 && (size_t)received == strlen(expected) && !memcmp(response, expected, (size_t)received);
}

static _Noreturn void hold_direct(k2rt_v04_session *s, uint32_t source, uint32_t destination, int sdk) {
    s->pd[source].uncertain = s->pd[destination].uncertain = true;
    const uint32_t both = (1u << source) | (1u << destination);
    s->report.pinned_mask |= both;
    s->report.ambiguous_mask |= both;
    fault(s, source, K2RT_V04_CHECK, K2RT_BACKEND, sdk);
    fprintf(stderr, "{\"event\":\"v04_graph_direct_hold\",\"source_pd\":%u"
            ",\"destination_pd\":%u,\"sdk\":%d}\n", source, destination, sdk);
    fflush(stderr);
    for (;;) pause();
}

#ifdef K2RT_ENABLE_DIRECT16
static uint64_t direct16_mix(uint64_t state, uint64_t value) {
    return (state ^ value) * UINT64_C(0x100000001b3);
}

static void direct16_graph_start(k2rt_v04_session *s) {
    if (s->direct16_pending) return;
    if (s->direct16_batch == UINT64_MAX) hold_direct(s, 0, 1, 0);
    char request[48], response[224];
    const uint64_t batch = s->direct16_batch + 1;
    const int size = snprintf(request, sizeof(request), "START16 %" PRIu64, batch);
    if (size <= 0 || (size_t)size >= sizeof(request)) hold_direct(s, 0, 1, 0);
    const ssize_t length = direct_message(s->direct_socket, request, size, response, sizeof(response));
    if (length <= 0) hold_direct(s, 0, 1, 0);
    response[length] = 0;
    uint64_t observed = 0;
    int parsed = -1;
    const int fields = sscanf(response, "READY16 %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNx64
                              " %" SCNu64 " %" SCNu64 " %" SCNx64 "%n", &observed,
                              &s->direct16_completed[0], &s->direct16_bytes[0], &s->direct16_digest[0],
                              &s->direct16_completed[1], &s->direct16_bytes[1], &s->direct16_digest[1], &parsed);
    if (fields != 7 || observed != batch || parsed != length) hold_direct(s, 0, 1, 0);
    s->direct16_batch = batch;
    s->direct16_pending = true;
}

static void direct16_reserve(k2rt_v04_session *s, uint32_t source, uint32_t destination, uint64_t bytes) {
    if (s->direct16_completed[source] == UINT64_MAX ||
        bytes > UINT64_MAX - s->direct16_bytes[source]) hold_direct(s, source, destination, 0);
}

static void direct16_complete(k2rt_v04_session *s, uint32_t source, uint64_t src, uint64_t dst, uint64_t bytes) {
    uint64_t checksum = direct16_mix(s->direct16_digest[source], ++s->direct16_completed[source]);
    checksum = direct16_mix(checksum, src);
    checksum = direct16_mix(checksum, dst);
    s->direct16_digest[source] = direct16_mix(checksum, bytes);
    s->direct16_bytes[source] += bytes;
}

static void direct16_graph_end(k2rt_v04_session *s) {
    if (!s->direct16_pending) return;
    char request[224], reply[48];
    const uint64_t batch = s->direct16_batch;
    const int length = snprintf(request, sizeof(request), "END16 %" PRIu64 " %" PRIu64 " %" PRIu64 " %016" PRIx64
                                " %" PRIu64 " %" PRIu64 " %016" PRIx64, batch,
                                s->direct16_completed[0], s->direct16_bytes[0], s->direct16_digest[0],
                                s->direct16_completed[1], s->direct16_bytes[1], s->direct16_digest[1]);
    snprintf(reply, sizeof(reply), "COMMIT16 %" PRIu64, batch);
    if (length <= 0 || (size_t)length >= sizeof(request) ||
        !exchange_direct(s->direct_socket, request, length, reply)) hold_direct(s, 0, 1, 0);
    s->direct16_pending = false;
}
#endif

static bool direct_extent(uint64_t address, uint64_t bytes, uint32_t pd) {
    const uint64_t bottom = (UINT64_C(2) + 4 * pd) << 32;
    /* XRE addresses retain the PD's 32-bit HBM window. */
    return !(address & UINT64_C(4095)) && address >= bottom && address - bottom < (UINT64_C(1) << 32) &&
           bytes <= (UINT64_C(1) << 32) - (address - bottom);
}

static int graph_copy_prepared(k2rt_v04_session *s, uint32_t source, uint64_t source_id, uint64_t source_offset,
                               uint32_t destination, uint64_t destination_id, uint64_t destination_offset,
                               uint64_t bytes) {
    const k2rt_v04_grant *sg = &s->pd[source].grant, *dg = &s->pd[destination].grant;
    if (s->direct_requested && source != destination && sg->pci == dg->pci && sg->model == dg->model &&
        sg->ordinal == (int)source && dg->ordinal == (int)destination &&
        bytes >= 4096 && bytes <= 128 * 1024 && !(bytes & 4095)) {
        const buffer *input = find_buffer(&s->pd[source], source_id, source_offset, bytes);
        const buffer *output = find_buffer(&s->pd[destination], destination_id, destination_offset, bytes);
        if (!input || !output) return K2RT_INVALID;
        const uint64_t src = input->base + source_offset, dst = output->base + destination_offset;
        if (direct_extent(src, bytes, source) && direct_extent(dst, bytes, destination)) {
            int rc = select_owner(s, destination);
            if (!rc) rc = select_owner(s, source);
            if (!rc) rc = connect_direct_window(s);
            if (rc) return fault(s, source, K2RT_V04_CHECK, rc, 0);
#ifdef K2RT_ENABLE_DIRECT16
            direct16_graph_start(s);
            direct16_reserve(s, source, destination, bytes);
#else
            const uint64_t sequence = s->direct_calls + 1;
            char request[128], reply[48];
            const int n = snprintf(request, sizeof(request), "START %" PRIu64 " %u %u %" PRIx64 " %" PRIx64
                                   " %" PRIu64, sequence, source, destination, src, dst, bytes);
            snprintf(reply, sizeof(reply), "READY %" PRIu64, sequence);
            if (n <= 0 || (size_t)n >= sizeof(request) || !exchange_direct(s->direct_socket, request, n, reply))
                return fault(s, source, K2RT_V04_CHECK, K2RT_OWNER, 0);
#endif
            const uint64_t start = now_ns();
            const int sdk = xpu_memcpy_peer(dg->ordinal, (void *)(uintptr_t)dst, sg->ordinal,
                                            (const void *)(uintptr_t)src, bytes);
            record_time(&s->direct_api_ns, start);
#ifdef K2RT_ENABLE_DIRECT16
            if (sdk) hold_direct(s, source, destination, sdk);
            direct16_complete(s, source, src, dst, bytes);
#else
            const int m = snprintf(request, sizeof(request), "RESULT %" PRIu64 " %d", sequence, sdk);
            snprintf(reply, sizeof(reply), "COMMIT %" PRIu64, sequence);
            if (m <= 0 || (size_t)m >= sizeof(request) || !exchange_direct(s->direct_socket, request, m, reply) || sdk)
                hold_direct(s, source, destination, sdk);
#endif
            ++s->direct_calls;
            s->direct_bytes += bytes;
            s->report.copy_bytes += bytes;
            return 0;
        }
    }
    const int rc = copy_prepared(s, source, source_id, source_offset, destination, destination_id,
                                 destination_offset, bytes);
    if (!rc && source != destination) graph_bridge_count(s, bytes);
    return rc;
}
