# SPDX-License-Identifier: Apache-2.0
"""Independent signed-integer oracle vs the actual 64 x 16 EW vector streams."""
from hashlib import sha256
import json
import numpy as np
from r4_oracle import project


def one(k,n):
    tiles,blocks=n//32,k//256
    rng=np.random.default_rng(k)
    q=rng.integers(0,32,size=(tiles,blocks,8,32,32),dtype='u1')
    x=np.full((blocks,8,32),127,dtype='<f4')
    x[:,7,31]=1
    x[1::2] *= -1
    # The first signed maximum produces -127. Force both signs and partial cancellation.
    x[1::2,0,0]=127
    x[2::4,:,1::2] *= -1
    codes=-x.astype('<i4')
    sc=rng.integers(0,64,(tiles,blocks,8,32),dtype='<i4')
    mn=rng.integers(0,64,sc.shape,dtype='<i4')
    sc[::3]=63
    q[::3]=31
    q[::3,:,7,31,:]=np.arange(32)
    sc[1::3]=25
    q[1::3]=22
    q[1::3,:,7,31,:]=np.arange(32)
    # Special lanes eliminate both minimum and scaled-dot contributions.
    q[:,:,:, :,15]=0
    mn[:,:,:,15]=0
    d=rng.integers(1,100,(tiles,blocks,32)).astype('<f4')/np.float32(1024)
    dm=rng.integers(1,100,d.shape).astype('<f4')/np.float32(128)
    def mac(a):
        return np.einsum('tbgkn,bgk->tbgn',a,codes,dtype='<i4',optimize=False)
    full=mac(q)
    reference=(full*sc).sum(2,dtype='<i4')
    corr=(codes.sum(2,dtype='<i4')[None,:,:,None]*mn).sum(2,dtype='<i4')
    hi,lo=mac(q>>2),mac(q&3)
    assert np.array_equal(full,4*hi+lo)
    # Flatten both N16 banks before the sliding additions, including dead lanes.
    def flat(arr):
        return arr.reshape(tiles,blocks//2,16,2,16).transpose(0,1,3,2,4).reshape(-1,32,16).astype('<f4')
    streams=np.concatenate([flat(hi),flat(lo)],axis=1)
    scales=flat(sc)
    scaled=streams*np.concatenate([scales,scales],axis=1)
    minimum=flat(mn*codes.sum(2,dtype='<i4')[None,:,:,None])
    for delta in (2,1,4):
        scaled=scaled[:,:-delta]+scaled[:,delta:]
    for delta in (4,2,1):
        minimum=minimum[:,:-delta]+minimum[:,delta:]
    def read(arr,offset):
        return arr[:,[offset+i for i in (0,16,8,24)]].reshape(tiles,blocks,32)
    high,low=read(scaled,0),read(scaled,32)
    y=np.float32(4)*high+low
    assert np.array_equal(y,reference.astype('<f4'))
    assert np.array_equal(read(minimum,0),corr)
    assert np.count_nonzero(y!=(high+np.float32(4)*low))>0
    assert np.count_nonzero(y!=read(scaled,0)*np.float32(4))>0
    assert np.count_nonzero(y!=y.reshape(-1,2,16)[:,::-1].reshape(y.shape))>0
    # Demonstrate why a direct running FP32 moment fails.
    naive=np.cumsum((full*sc).astype('<f4'),axis=2,dtype='<f4')[:,:,-1,:]
    wrong=int(np.count_nonzero(naive!=y))
    assert wrong
    dif=y.astype('<i4')-reference
    counts={}
    for bits in (24,25):
        step=1<<(bits-23)
        tie=(abs(reference)>=1<<bits)&(abs(reference)<1<<(bits+1))&(reference%step==step//2)
        assert (y.astype('<i4')[tie]%(2*step)==0).all()
        for sign in (-1,1):
            for direction in (-1,1):
                m=tie&(reference*sign>0)&(direction*dif>0)
                counts[f'{bits},{sign},{direction}']=int(m.sum())
                assert counts[f'{bits},{sign},{direction}']
    words=np.stack([q>>2,q&3],axis=1)
    w=(words[:,:,:,:,::2,:]|(words[:,:,:,:,1::2,:]<<4)).tobytes()
    metadata=b''.join(a.astype('<f2').tobytes() for a in (sc,mn,d,dm))
    from normal_ref import transform
    got=project(x.tobytes(),w,metadata,k,n,layout='original')
    altered=transform(metadata,k,n,inverse=False)
    assert transform(altered,k,n,inverse=True)==metadata
    assert project(x.tobytes(),w,altered,k,n,layout='normal10')==got
    result=np.zeros((tiles,32),'<f4')
    for i in range(blocks):
        result+=(-d[:,i])*reference[:,i].astype('<f4')-(-dm[:,i])*corr[:,i].astype('<f4')
    result[result==0]=0
    assert result.tobytes()==got['y'] and np.all(result[:,15]==0)
    return dict(k=k,n=n,halfway=counts,naive_different=wrong,blocks=reference.size,
                peak=int(abs(reference).max()),y_sha256=sha256(got['y']).hexdigest())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps([one(2048,12288),one(4096,2048)],indent=2))
