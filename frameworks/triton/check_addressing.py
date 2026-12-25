"""Compile semantic mutations with Triton itself. No device or SDK."""
from pathlib import Path
import tempfile
import shutil
import subprocess
import sys
from types import ModuleType

from frontend import compile_kernel, load_fn, projection

reference = Path(__file__).with_name("projection.py").read_text()


def reject(fn, shape):
    try:
        compile_kernel(fn,*shape)
    except ValueError:
        return
    raise AssertionError(f"unsupported kernel accepted: {fn.__name__} {shape}")


def main():
    cases = (
        ("tl.program_id(0)", "tl.program_id(1)"),
        ("row * K + k", "row * K + k + 1"),
        ("row * K + k", "k * K + row"),
        ("k * N + col", "col * K + k"),
        ("k * N + col", "k * N + row"),
        ("a + row", "b + row"),
        ("out + row * N + col", "out + col * N + row"),
        ("left * right", "left + right"),
        ("tl.int32)", "tl.uint8).to(tl.int32)"),
        ("tl.sum(", "tl.max("),
        ("col, value)", "col, value + 1)"),
    )
    with tempfile.TemporaryDirectory() as root:
        nested=Path(root)
        # If the reference itself becomes a transposed implementation,
        # reject it even when the exact same file is the requested input.
        shadow=nested/'projection.py'
        shadow.write_text(reference.replace('k * N + col','col * K + k'))
        shutil.copyfile(Path(__file__).with_name('frontend.py'),nested/'frontend.py')
        probe=subprocess.run([sys.executable,'-B',nested/'frontend.py',shadow,'projection',
                              '3','8','5',nested/'bad'],capture_output=True,timeout=30)
        assert probe.returncode and b'untrusted Triton projection reference' in probe.stderr
        assert not (nested/'bad').exists()
        # A same-named module on sys.path, or an already imported module,
        # cannot replace the trusted reference or gain import-time execution.
        sys.path.insert(0,root)
        sys.modules['projection']=ModuleType('projection')
        sys.modules['projection'].projection=load_fn(shadow,'projection')
        reject(sys.modules['projection'].projection,(3,8,5))
        compile_kernel(projection,3,8,5)
        print('PASS reference replacement and module shadowing rejected')
        for i,(before, after) in enumerate(cases):
            assert before in reference
            file = Path(root)/f'mutant_{i}.py'
            file.write_text(reference.replace(before,after,1))
            reject(load_fn(file,'projection'),(3,8,5))
            print('rejected',before,'->',after)
    for k in (1,2,4,8,16,32,64):
        ttir,c,manifest=compile_kernel(projection,3,k,5)
        assert manifest['grid']==[3,5,1] and manifest['k']==k
        assert 'k2rt_matmul_integer(' in c and 'tt.store' in ttir and 'tt.load' in ttir
    for shape in [(0,8,5),(1,3,1),(1,128,1),(1,64,2**25),(2**25,64,1),(65536,2,32768),
                  (True,8,5),(1,8.0,5)]:
        reject(projection,shape)
    print('PASS 11 TTIR mutations, 7 legal K values and 8 shape controls')


if __name__=='__main__':
    if not __debug__: raise RuntimeError("assertions required")
    main()
