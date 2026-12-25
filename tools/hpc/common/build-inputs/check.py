# SPDX-License-Identifier: MIT
"""Offline checks only. Never launches the device or opens a session."""
from pathlib import Path
from hashlib import sha256
import argparse, array, math, sys

D = Path(__file__).resolve().parent

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def fixed(path):
    pins = {}
    for line in (D / 'fixed.sha256').read_text().splitlines():
        h, name = line.split()
        require(Path(name).name==name and name not in pins, 'bad manifest')
        pins[name]=h
    require(len(pins)==374 and not path.is_symlink(), 'snapshot')
    require(set(p.name for p in path.iterdir()) == set(pins), 'inventory')
    for name,h in pins.items():
        p=path/name
        require(not p.is_symlink() and p.is_file() and sha256(p.read_bytes()).hexdigest()==h, name)

def compare(m,a,b):
    require(sys.byteorder=='little' and array.array('f').itemsize==4,'requires little-endian float32')
    require(len(a)==len(b)==m*6144*4,'matrix length')
    if a!=b:
        i=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)//4
        raise ValueError(f'first difference at row {i//6144}, column {i%6144}')
    require(all(map(math.isfinite,array.array('f',a))), 'nonfinite')
    return sha256(a).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    cmd=p.add_subparsers(dest='op',required=True)
    cmd.add_parser('fixed').add_argument('path',type=Path)
    y=cmd.add_parser('matrix')
    y.add_argument('rows',type=int,choices=[1,64,128,129,256,384,512,513,768,1024])
    y.add_argument('control',type=Path)
    y.add_argument('candidate',type=Path)
    cmd.add_parser('test')
    args=p.parse_args()
    if args.op=='fixed':
        fixed(args.path)
    elif args.op=='matrix':
        require(not args.control.samefile(args.candidate),'same file')
        print(compare(args.rows,args.control.read_bytes(),args.candidate.read_bytes()))
    else:
        a=bytes(6144*4)
        compare(1,a,a)
        for x,y in [(a,a[:-4]),(a,a[:-1]+b'\x80'),(b'\0\0\x80\x7f'+a[4:],)*2]:
            try:compare(1,x,y)
            except ValueError:continue
            raise RuntimeError('expected failure')
        print('PASS length, signed zero, nonfinite controls')
