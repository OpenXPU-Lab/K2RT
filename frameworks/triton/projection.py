"""Signed byte matrix product. One Triton program computes one i32 result."""
import triton
import triton.language as tl


@triton.jit
def projection(a, b, out, K: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    k = tl.arange(0, K)
    left = tl.load(a + row * K + k).to(tl.int32)
    right = tl.load(b + k * N + col).to(tl.int32)
    value = tl.sum(left * right, 0)
    tl.store(out + row * N + col, value)
