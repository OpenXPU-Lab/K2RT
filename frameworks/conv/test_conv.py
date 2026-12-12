"""Offline integration tests through the Rust DSO + mock XDNN provider."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

EXE = Path(sys.argv[1]).resolve()


def invoke(base, shape, mode='full', fault=None, fail=False):
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run([EXE, mode, '1', base, *map(str,shape)], cwd=tmp,
                             env=dict(os.environ, K2RT_MOCK_FAIL=fault or ''),
                             capture_output=True, text=True)
        dest = Path(tmp)
        if fail:
            assert run.returncode and not (dest/'receipt.json').exists(), run
            if fault in ('submit','wait','copy'):
                assert 'MOCK free' not in run.stdout and 'consumed=0' in run.stderr
            return
        assert run.returncode == 0, run
        receipt = json.loads((dest/'receipt.json').read_text())
        n = receipt['positions']
        calls = (n+127)//128
        assert receipt['guard_checks']==12*max(1,calls)
        assert receipt['rounds'][-1]['resident_hits']==3*max(0,calls-1)
        assert receipt['consumed']==1 and receipt['allocated_mask']==0
        assert run.stdout.count('MOCK wait explicit')==calls
        return (np.fromfile(dest/'dots.f32','<f4').reshape(n,shape[1]),
                np.fromfile(dest/'y.f32','<f4').reshape(shape[1],n))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        shape = (32,64,11,17)
        c,o,h,w = shape
        rng = np.random.default_rng(983)
        x = rng.normal(size=(c,h,w)).astype('f')
        weight = rng.normal(size=(o,c,3,3)).astype('f')*np.geomspace(.01,3,o).astype('f')[:,None,None,None]
        bias = rng.normal(size=o).astype('f')
        weight[0]=0
        for name,v in zip(('x','w','bias'),(x,weight,bias)):
            v.tofile(base/(name+'.f32'))
        sx = np.abs(x).max()
        sw = np.abs(weight).max(axis=(1,2,3))
        qx = np.rint(x*127/sx).astype(np.int32)
        qw = np.rint(weight*127/np.where(sw>0,sw,1)[:,None,None,None]).astype(np.int32)
        padded = np.pad(qx,((0,0),(1,1),(1,1)))
        dots = sum(qw[:,:,i,j] @ padded[:,i:i+h,j:j+w].reshape(c,-1) for i in range(3) for j in range(3))
        y = dots.astype('f')*(sx*sw[:,None]/np.float32(127*127))+bias[:,None]
        for mode,n in [('audit',0),('single',128),('full',h*w)]:
            raw,actual=invoke(base, shape, mode)
            np.testing.assert_array_equal(raw,dots.T[:n])
            np.testing.assert_array_equal(actual,y[:,:n])
        # Verify that a periodic border, a reversed kernel, and a single
        # shared weight maximum all give distinct observed results.
        wrapped = np.pad(qx,((0,0),(1,1),(1,1)),mode='wrap')
        for i,j in [(0,0),(0,w-1),(h-1,0),(h-1,w-1)]:
            patch = padded[:,i:i+3,j:j+3]
            for bad in (wrapped[:,i:i+3,j:j+3],patch[:,::-1,::-1]):
                assert np.any(raw[i*w+j] != (qw*bad).sum(axis=(1,2,3)))
        assert not np.allclose(actual,raw.T*(sx*sw.max()/16129)+bias[:,None])
        for fault in ('guard','weight','submit','wait','free','copy','stream'):
            invoke(base,shape,fault=fault,fail=True)
        for bad in [(31,o,h,w),(c,o,h,0),(c,321,h,w),(c,o,h,65),(c,o,h,'17x')]:
            invoke(base,bad,fail=True)
        x.fill(0)
        x.tofile(base/'x.f32')
        raw,actual=invoke(base,shape)
        assert not raw.any() and np.all(actual==bias[:,None])
        x.flat[1]=np.nan
        x.tofile(base/'x.f32')
        invoke(base,shape,fail=True)
        (base/'x.f32').write_bytes(b'')
        invoke(base,shape,fail=True)
    print('PASS conv integration, independent integer reference, borders, scales, tails, invalid inputs and SDK faults')


if __name__=='__main__':
    main()
