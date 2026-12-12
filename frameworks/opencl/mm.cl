// OpenCL C 1.2. NDRange (N,M), zero global offset. K and N are build constants.
__kernel void mm(__global const char *left, __global const char *right,
                 __global int *result) {
    size_t col = get_global_id(0);
    size_t row = get_global_id(1);
    int total = 0;
    for (int p = 0; p < K; ++p)
        total += left[row*K+p] * right[p*N+col];
    result[row*N+col] = total;
}
