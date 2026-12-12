// Ordered kernel arguments: tokens, output-major weights, destination.
// Dispatch (N, M) with zero offsets. K, M and N are build constants.
kernel void project(global const char *tokens, global const char *filters,
                    global int *out) {
    size_t item = get_global_id(1);
    size_t feature = get_global_id(0);
    int sum = 0;
    for (int i = 0; i < K; i++) {
        sum += filters[7 + feature * (K+2) + i] * tokens[3 + item*(K+5) + i];
    }
    out[4 + item*(N+3) + feature] = sum;
}
