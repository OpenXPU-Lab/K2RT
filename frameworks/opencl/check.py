"""Run only with check.sh, which supplies a freshly built, verified CPU double."""
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys

from lower import lower

ROOT=Path.cwd()
HERE=Path(__file__).resolve().parent
SAMPLE=(HERE/'mm.cl').read_bytes()


def reject(src,shape,out):
    try:
        lower(src,*shape,out)
    except ValueError as err:
        assert not out.exists()
        print("reject",shape,str(err).splitlines()[0])
        return
    raise AssertionError('bad source accepted')


def check_negative(out):
    for before,after in [(b'left[row*K+p]',b'left[p*K+row]'),
                         (b'right[p*N+col]',b'right[col*K+p]'),
                         (b'char *left',b'uchar *left'),
                         (b'int *result',b'short *result'),
                         (b'get_global_id(0)',b'get_global_id(1)'),
                         (b'total = 0',b'total = 1'),
                         (b'total +=',b'total -='),
                         (b'p < K',b'p <= K'),
                         (b'row*N+col',b'row*N+col+1'),
                         (b'__global int',b'__local int'),
                         (b'= total;',b'= total; result[0]=1;'),
                         (b'__kernel',b'#include "forbidden"\n__kernel')]:
        assert SAMPLE.count(before)==1
        reject(SAMPLE.replace(before,after),(2,5,3),out)
    for shape in [(0,1,1),(1,65,1),(1,64,2**31),(2**32,1,1)]:
        reject(SAMPLE,shape,out)


def run(*args):
    subprocess.run(args,check=True)


def case(m,k,n,out,lib,vendor):
    d=out/f'{m}x{k}x{n}'
    manifest=lower(SAMPLE,m,k,n,d)
    assert manifest['graphs']==m*((n+31)//32)
    assert sha256((d/'mm.ll').read_bytes()).hexdigest()==manifest['ir_sha256']
    # A distinct source with renamed variables and fully expanded constants
    # must yield precisely the same SPIR64 instructions and metadata.
    alt=SAMPLE.replace(b'total',b'acc').replace(b'*K',f'*{k}'.encode())
    assert lower(alt,m,k,n,d/'equivalent')['ir_sha256']==manifest['ir_sha256']
    run('clang','-x','cl','-cl-std=CL1.2','-O2','-Werror','-fPIC',f'-DK={k}',f'-DN={n}',
        '-c',HERE/'mm.cl','-o',d/'oracle.o')
    run('cc','-shared','-fPIC','-O2',f'-DM={m}',f'-DN={n}',HERE/'test_control.c',d/'oracle.o',
        '-Wl,-z,defs','-o',d/'oracle.so')
    run('cc','-shared','-fPIC','-std=c11','-O2','-Wall','-Wextra','-Werror','-Iinclude','-Itensor',
        '-Ibackends/kl1','-Iframeworks/opencl',d/'mm.c','tensor/matmul_integer.c',f'-L{lib}',
        '-lk2rt-kl1','-Wl,-z,defs',f'-Wl,-rpath-link,{vendor}/xre',f'-Wl,-rpath-link,{lib}',
        '-o',d/'mm.so')
    symbols=subprocess.check_output(['nm','-D',d/'mm.so']).decode()
    assert ' U k2rt_kl1_run_one' in symbols and ' T k2rt_opencl_mm' in symbols
    assert 'cpu_oracle' not in symbols and 'get_global_id' not in symbols
    oracle=C.CDLL(str(d/'oracle.so')).cpu_oracle
    mm=C.CDLL(str(d/'mm.so')).k2rt_opencl_mm
    mm.argtypes=[C.c_int32,C.POINTER(C.c_uint64),C.c_void_p,C.c_uint64,C.c_void_p,
                 C.c_uint64,C.c_void_p,C.c_uint64,C.POINTER(C.c_uint32)]
    mm.restype=C.c_int32
    a=(C.c_int8*(m*k))(*[(i*73)%256-128 for i in range(m*k)])
    b=(C.c_int8*(k*n))(*[127-(i*29)%256 for i in range(k*n)])
    expected=(C.c_int32*(m*n))()
    oracle(a,b,expected)
    ref=[sum(a[row*k+p]*b[p*n+col] for p in range(k)) for row in range(m) for col in range(n)]
    assert list(expected)==ref
    (d/'a.bin').write_bytes(bytes(a))
    (d/'b.bin').write_bytes(bytes(b))
    (d/'expected.bin').write_bytes(struct.pack(f'<{m*n}i',*ref))
    for hal in (0,1):
        actual=(C.c_int32*(m*n))()
        dims=(C.c_uint64*2)(n,m)
        done=C.c_uint32(99)
        def issue(an):
            return mm(hal,dims,a,an,b,len(b),actual,4*m*n,C.byref(done))
        assert issue(len(a)-1)==-1 and not done.value
        dims[0]+=1
        assert issue(len(a))==-1 and not done.value
        dims[0]=n
        assert issue(len(a))==0 and done.value==manifest['graphs'] and list(actual)==ref
        (d/('hal.bin' if hal else 'native.bin')).write_bytes(bytes(actual))
        print('PASS',m,k,n,'hal' if hal else 'native',done.value,'graphs',m*n,'i32',
              sha256(bytes(actual)).hexdigest(),flush=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError("assertions required")
    out,lib,vendor=map(Path,sys.argv[1:])
    check_negative(out/'rejected')
    for shape in [(1,4,3),(2,5,7),(2,64,33),(1,1,1)]: case(*shape,out,lib,vendor)
    print('OpenCL CL1.2 SPIR64 -> KL1 host controls PASS; no device used')
