# SPDX-License-Identifier: Apache-2.0
"""CPU model of two signed W13 planes, original Q8_K and 16-group windows."""
import numpy as np
from w5oracle import _encode


def shape(k, n):
    if (k, n) not in ((2048,12288), (4096,2048)):
        raise ValueError('Q5_K shape')
    return n//32, k//32, k//256


def digits(w, k, n):
    """Generate W13 planes from the original W5 byte layout for cross-checks."""
    tiles, groups, _ = shape(k,n)
    a = np.frombuffer(w, 'u1').reshape(tiles,groups,32,32)
    if a.max() > 31:
        raise ValueError('unsigned five-bit digit')
    d = np.stack((a >> 2, a & 3), axis=1)
    return (d[:,:,:,0::2] | (d[:,:,:,1::2] << 4)).tobytes()


def tree(x, order):
    for delta in order:
        x = x[:,:,:-delta] + x[:,:,delta:]
    return x[:,:,0]


def normal_or_zero(values):
    if (not np.isfinite(values).all() or
            np.any((values!=0) & (abs(values)<np.finfo('f4').tiny))):
        raise ValueError('nonfinite or subnormal F32 intermediate')


def project(x, w, meta, k, n, *, layout):
    tiles, groups, blocks = shape(k,n)
    if (len(x),len(w),len(meta)) != (4*k,k*n,n*blocks*36):
        raise ValueError('size')
    _,_,aq,gains,sums = _encode(x,k)
    codes = np.asarray(aq,'i1')
    gain = np.asarray(gains,'<f4')
    total = np.asarray(sums,'<f4')
    normal_or_zero(gain)
    panel = np.zeros((groups,64),'i1')
    panel[:,:32] = codes
    from normal_ref import transform
    if layout not in ('original','normal10'):
        raise ValueError('explicit metadata layout required')
    normal = layout == 'normal10'
    if normal:
        transform(meta,k,n,inverse=True)
    fields = np.frombuffer(meta,'<f2').astype('<f4')
    if not np.isfinite(fields).all():
        raise ValueError('metadata')
    sc,mn,d,dm = np.split(fields,[groups*n,2*groups*n,(2*groups+blocks)*n])
    for a in (sc,mn):
        value = a*1024 if normal else a
        if np.signbit(value).any() or np.any((value>63)|(value!=np.floor(value))):
            raise ValueError('coefficient')
    sc = sc.reshape(tiles,blocks,8,32)
    mn = mn.reshape(tiles,blocks,8,32)
    weights = np.frombuffer(w,'u1').reshape(tiles,2,groups,16,32)
    moments = []
    for j,mask in enumerate((0x88,0xcc)):
        plane = weights[:,j]
        if np.any(plane & mask):
            raise ValueError('digit')
        mac = np.zeros((tiles,groups,32),'<i4')
        for parity in (0,1):
            nib = ((plane >> (4*parity)) & 15).astype('i1')
            mac += np.einsum('tgkn,gk->tgn',nib,codes[:,parity::2],dtype='<i4',optimize=False)
        moments.append(tree(mac.reshape(tiles,blocks,8,32).astype('<f4')*sc,(2,1,4)))
    corr = tree(total.reshape(1,blocks,8,1)*mn,(4,2,1))
    high,low = moments
    rounded = np.float32(4)*high + low
    dg = d.reshape(tiles,blocks,32)*gain[None,:,None]
    dmg = dm.reshape(tiles,blocks,32)*gain[None,:,None]
    if normal:
        # Both layouts must stay in the admitted normal FP32 gain/product domain.
        for field in (d,dm):
            product = field.reshape(tiles,blocks,32).astype('<f8')*gain[None,:,None]
            if np.any((product!=0) & (abs(product)<np.finfo('f4').tiny*1024)):
                raise ValueError('original gain product would be subnormal')
        if not np.isfinite(dg).all() or not np.isfinite(dmg).all():
            raise ValueError('scaled gain product overflow')
    for factor,term in ((dg,rounded),(dmg,corr)):
        normal_or_zero(factor)
        normal_or_zero(factor*term)
    terms = dg*rounded - dmg*corr
    normal_or_zero(terms)
    y = np.zeros((tiles,32),'<f4')
    for base in range(0,blocks,2):
        y += terms[:,base]
        normal_or_zero(y)
        y += terms[:,base+1]
        normal_or_zero(y)
    if not np.isfinite(y).all():
        raise ValueError('output')
    y[y==0] = 0
    return dict(y=y.tobytes(), q=panel.tobytes()+bytes(2*k+1024),
                sums=total.repeat(32).tobytes(), gain=gain.tobytes().ljust(64,b'\0'))
