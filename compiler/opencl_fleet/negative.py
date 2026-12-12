"""Mutations intentionally stay within legal OpenCL where possible."""
from pathlib import Path

SAMPLE = Path(__file__).with_name("projection.cl").read_bytes()

def negative(compile_source):
    mutations = [
        (b'get_global_id(0)', b'get_global_id(1)'),
        (b'global const char *filters', b'global const uchar *filters'),
        (b'global int *out', b'global short *out'),
        (b'int sum', b'volatile int sum'),
        (b'int sum = 0', b'int sum = 1'),
        (b'i < K', b'i <= K'),
        (b'i++', b'i--'),
        (b'sum +=', b'sum -='),
        (b'item*(K+5)', b'feature*(K+5)'),
        (b'feature * (K+2)', b'feature * i'),
        (b'feature * (K+2)', b'feature * (K-1)'),
        (b'item*(N+3)', b'item*2'),
        (b'item*(N+3)', b'item*2147483647'),
        (b'+ feature]', b'+ (uchar)feature]'),
        (b'= sum;', b'= sum; out[0]=0;'),
        (b'kernel void', b'#define INJECT 1\nkernel void'),
        (b'kernel void', b'int helper(int a){return a;} kernel void'),
        (b'7 + feature', b'7 + get_global_id(2) + feature'),
        (b'] * tokens[', b'] * filters['),
        (b'item = get_global_id', b'item = 1 + get_global_id'),
    ]
    def reject(src, shape):
        try:
            compile_source(src, shape)
        except ValueError as err:
            return str(err).splitlines()[0]
        raise AssertionError((src,shape))
    errors = []
    for before,after in mutations:
        assert SAMPLE.count(before)==1
        errors.append(reject(SAMPLE.replace(before,after),(3,7,35)))
    for shape in [(0,1,1),(1,65,1),(2**32,1,2),(1,2,2**31)]:
        errors.append(reject(SAMPLE,shape))
    return errors
