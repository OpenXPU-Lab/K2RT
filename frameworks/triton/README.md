# Triton signed matrix projection

The frontend accepts a trusted Triton 3.3.1 JIT function with three typed pointers followed by constant K and N. It invokes the original compiler to produce TTIR. A structural comparison checks the full optimized entry against the signed byte matrix product in [projection.py](projection.py). The compiler's CUDA options supply language builtins during TTIR generation. Device execution uses the generated C binding and the common K2RT integer tensor library.

From the project root, run:

```sh
python frameworks/triton/frontend.py my_kernel.py my_entry 1 64 32 build/triton
cc -std=c11 -O2 -fPIC -shared -Iinclude -Itensor -Ibackends/kl1 \
  build/triton/entry.c tensor/matmul_integer.c -L"$KL1_LIB" -lk2rt-kl1 -o build/triton/entry.so
```

The entry returns the backend error and number of completed tiles. Provide row-major signed int8 A[M,K] and B[K,N], an int32 output [M,N], and a grid of (M,N,1). K is a power of two up to 64. Pointer positions and products must fit the importer's exact integer bounds. Unsupported semantics fail during conversion. The supported frontend is ahead-of-time and does not install a Triton runtime driver. The [check](check.py) can run the original Triton interpreter or the generated binding independently. [Triton release](https://pypi.org/project/triton/3.3.1/) · [Reduction semantics](https://triton-lang.org/main/python-api/generated/triton.language.sum.html)

Keep the bundled reference unchanged. Place new programs in separate files. The importer resolves its reference beside the frontend, verifies the pinned SHA-256 after CRLF normalization and passes the same bytes to the JIT source inspector and Python interpreter. A same-named module on the import path cannot substitute for the reference. Loading a user program still executes Python code. Only compile trusted inputs in a trusted Python environment.

Run `python3 -B frameworks/triton/check_addressing.py` to check reference replacement, module shadowing, bounds, operand addresses, signed conversion, reduction and writeback. The supported address expressions are `A[row*K+k]`, `B[k*N+col]` and `Y[row*N+col]`. This is an exact TTIR pattern check, with no hardware calls.
