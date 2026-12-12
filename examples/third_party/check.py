"""Compare all three quantized tensors of each invocation to an independent interpreter."""
from pathlib import Path
import hashlib
import sys

ref,actual=map(lambda f:Path(f).read_bytes(),sys.argv[1:3])
assert len(ref)==len(actual)==256*33
for i,(a,b) in enumerate(zip(ref,actual)):
    if a!=b:
        raise ValueError(f"input {i//33-128} element {i%33} expected {a} got {b}")
print("PASS 256 inputs, 8192 intermediate bytes, 256 final bytes",hashlib.sha256(actual).hexdigest())
