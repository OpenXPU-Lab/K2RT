"""Independent CPU verifier for the fixed SD1.5 capture. No device APIs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FILES = {
    'bias.f32': (1280, 'd82afa0693be891563eccf329adcb249ff70bb413f173301e71314b9a8ca3764'),
    'w.f32': (3686400, '730efc0df3ca9c2a05685195293bd5e41eea01072ad5e37bae5d9dbe66c6d286'),
    'x.i8': (1310720, 'c115ec89843146fbdb4d3509f5438437b031d45e6611c2de644f7f06464fa4b4'),
    'x.f32': (5242880, '02ffb1e28fc036a791cb88929d7b5791c077d485f8022e49649ccfe089a380d7'),
    'channel.i8': (921600, '326493988efe4641af1d5f5948c4f9d256411881436870c9f3689fb8bd0f9a83'),
    'oracle.f32': (5242880, '30d5a3fd508931fd13c583e3c3668600afa2525322a95b4cd1e7c0c248455a37'),
    'channel.scales': (1280, '6225f803a8c301098d6eea568d846df3b577aedff19180170f0d6eabad1b0033'),
    'channel.oracle': (5242880, '299667c4aa847cb4a35af4b6c594b2b55543115049f3cb00c5aca8eb0efd9e48'),
}
STAGES = {'audit': 0, 'single': 128, 'full': 4096}


def require(ok, where):
    if not ok:
        raise ValueError(where)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(root, name):
    data = (root/name).read_bytes()
    require((len(data), sha(data)) == FILES[name], 'input identity '+name)
    return np.frombuffer(data, dtype='i1' if name.endswith('.i8') else '<f4')


def metrics(actual, ref):
    diff = actual.astype('d') - ref
    return dict(max_abs=float(np.abs(diff).max()), rms=float(np.sqrt(np.mean(diff**2))),
                rel_l2=float(np.linalg.norm(diff)/np.linalg.norm(ref.astype('d'))))


def reference(root):
    x = load(root, 'x.f32').reshape(320,64,64)
    w = load(root, 'w.f32').reshape(320,320,3,3)
    bias = load(root, 'bias.f32')[:,None]
    fp = load(root, 'oracle.f32').reshape(320,-1)
    quant = load(root, 'channel.oracle').reshape(320,-1)
    sx = np.abs(x).max()
    sw = np.abs(w).max(axis=(1,2,3))
    qx = np.rint(x*127/sx).astype('i1')
    qw = np.rint(w*127/sw[:,None,None,None]).astype('i1')
    for value, name in [(qx,'x.i8'), (qw,'channel.i8'), (sw,'channel.scales')]:
        require(np.array_equal(value.ravel(), load(root,name)), 'quantization '+name)
    require(sx==3.340569257736206 and len(np.unique(sw))>1, 'axis')
    # Nine independent, unflipped shifts. FP64 products and partial sums
    # are exact integers (all intermediates bounded by 2880*127**2).
    padded = np.pad(qx.astype('d'), ((0,0),(1,1),(1,1)))
    dots = np.zeros((320,4096),dtype='d')
    for i in range(3):
        for j in range(3):
            dots += qw[:,:,i,j].astype('d') @ padded[:,i:i+64,j:j+64].reshape(320,-1)
    max_dot = int(np.abs(dots).max())
    require(max_dot < 2**24, 'fixture dots not exactly representable as FP32')
    dots = dots.astype('<f4')
    y = dots * (sx*sw[:,None]/np.float32(127*127)) + bias
    # Explicitly reject periodic padding, kernel reversal and broadcast
    # of a single output scale. All four corners are tested independently.
    wrap = np.pad(qx.astype('i4'), ((0,0),(1,1),(1,1)), mode='wrap')
    corners = []
    for i,j in [(0,0),(0,63),(63,0),(63,63)]:
        correct = dots[:,64*i+j]
        patch = padded[:,i:i+3,j:j+3]
        require(np.array_equal(correct,(qw*patch).sum(axis=(1,2,3))), 'scalar corner')
        counts = [int(np.count_nonzero(correct!=(qw*p).sum(axis=(1,2,3))))
                  for p in (wrap[:,i:i+3,j:j+3], patch[:,::-1,::-1])]
        require(min(counts)>0, 'insensitive corner')
        corners.append(counts)
    shared = int(np.count_nonzero(y!=dots*(sx*sw.max()/np.float32(127*127))+bias))
    require(shared>0, 'insensitive channel scales')
    mq, mf = metrics(y,quant), metrics(y,fp)
    require(mq['max_abs']<1e-4 and mq['rel_l2']<1e-5, 'independent W8A8 convolution')
    require(abs(mf['rel_l2']-0.023119892925024033)<1e-5, 'FP32 error vs original W5 metadata')
    report = dict(positions=4096,filters=320,elements=y.size,integer_dot_absmax=max_dot,
                  activation_max=float(sx),distinct_weight_maxima=int(len(np.unique(sw))),
                  corner_mismatches_wrap_and_reversal=corners,shared_scale_mismatches=shared,
                  versus_pytorch_w8a8=mq,versus_pytorch_fp32=mf)
    return dots,y,report


def hashes(dots,y):
    return {stage:{'dots.f32':sha(dots[:,:n].T.tobytes()),'y.f32':sha(y[:,:n].tobytes())}
            for stage,n in STAGES.items()}


def verify(dots,y,dest,stage,pd):
    n = STAGES[stage]
    expected = hashes(dots,y)[stage]
    for name,digest in expected.items():
        require(sha((dest/name).read_bytes())==digest,'readback '+name)
    receipt = json.loads((dest/'receipt.json').read_text())
    nr = max(1,n//128)
    expected_fields = dict(mode=stage,profile='conv320',custom=0,pd=pd,positions=n,input_channels=320,
                           height=64,width=64,pci=256,model=0,m=128,n=320,k=2880,capacity=4194304,
                           consumed=1,release_error=0,allocated_mask=0,backing_allocs=1,guard_checks=12*nr,
                           serial=3+nr*(10 if n else 9),pinned_bytes=921600+512+2*576,
                           peak_bytes=921600+368640+163840+3*512+3*576)
    for key,val in expected_fields.items():
        require(receipt[key]==val and type(receipt[key]) is type(val),'receipt '+key)
    require(all(receipt[k]>0 for k in ('pid','stream','generation')) and len(receipt['rounds'])==nr,
            'receipt identity')
    resident = 921600+512+2*528
    scratch = 368640+163840+2*512+528
    for i,r in enumerate(receipt['rounds']):
        require(r['requests']==6*(i+1) and r['reused']==6*i and r['resident_hits']==3*i and
                r['h2d_bytes']==resident+(i+1)*scratch and r['d2h_bytes']==(i+1)*(resident+scratch) and
                (r['compute_wait_ns']>0 if n else r['compute_wait_ns']==0), 'round '+str(i))
    return dict(stage=stage,pd=pd,values_compared=320*n,hashes=expected)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('fixture', type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--hashes',action='store_true')
    g.add_argument('--check',nargs=3,metavar=('DIRECTORY','STAGE','PD'))
    args = p.parse_args()
    dots,y,report = reference(args.fixture)
    if args.check:
        dest,stage,pd = args.check
        report = verify(dots,y,Path(dest),stage,int(pd))
    elif args.hashes:
        report = hashes(dots,y)
    print(json.dumps(report,indent=2,allow_nan=False))
