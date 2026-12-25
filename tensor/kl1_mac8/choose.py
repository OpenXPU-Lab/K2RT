"""Precision-preserving algorithm policy built from paired, verified resident timings."""
from dataclasses import dataclass
from hashlib import sha256

PINS = {
    'block8':'21d95b98b745e22f1a3bfcde90569ae2e86bd41deb5872bb96b5e9dce18aa6bb',
    'panel8':'61a8ddf674cf1fcfafd4f73a5670df5f5cc81fce83ce2c7b8c020226cc34930e',
    'radix8':'b5bf9d13236696f0e15a9e078ab40b0b33f9a7f542d295a94cd0e852a81601fd',
}


@dataclass(frozen=True)
class Matrix:
    pd: int
    m: int
    n: int
    k: int
    mode: int
    encoding: str

    def candidates(self):
        if any(type(v) is not int for v in (self.pd,self.m,self.n,self.k,self.mode)):
            raise TypeError('integer geometry')
        if not (self.pd in (0,1) and 1<=self.m<=32 and 128<=self.n<=4096 and self.n%128==0
                and 32<=self.k<=4096 and self.k%32==0 and self.mode in (16,18,19)):
            raise ValueError('outside KL1 panel ABI')
        fits=self.m*(self.k//32)<=64
        if self.encoding=='signed_codes':
            return ('block8','panel8') if fits else ('block8',)
        if self.encoding=='signed_q13_pair' and self.mode!=19 and self.m<=16 and fits:
            return ('radix8',)
        raise ValueError('unavailable activation contract')


def load_profile(payload, *, trusted_sha256):
    """Accept a local, pinned CSV produced after strict evidence verification.

    The digest must be supplied independently. Records do not authorize execution.
    """
    import csv
    import io
    from fractions import Fraction
    if sha256(payload).hexdigest()!=trusted_sha256:
        raise ValueError('timing digest')
    totals={}
    ids=set()
    for r in csv.DictReader(io.StringIO(payload.decode('ascii'))):
        sample=(r['window'],r['case'])
        if sample in ids:
            raise ValueError('duplicate measurement')
        ids.add(sample)
        alg,=(a for a,h in PINS.items() if r['image']==h)
        if r['scaled']!='1' or r['digits'] not in ('','1','2'):
            raise ValueError('unsupported numeric profile')
        key=Matrix(*(int(r[f]) for f in ('pd','M','N','K','mode')),
                   'signed_q13_pair' if r['digits']=='2' else 'signed_codes')
        ns,count=int(r['total_ns']),int(r['launches'])
        if alg not in key.candidates() or min(ns,count)<=0 or ns!=int(r['submit_ns'])+int(r['tail_ns']):
            raise ValueError('unusable timing')
        data=totals.setdefault(key,{}).setdefault(alg,[0,0])
        data[0]+=ns
        data[1]+=count
    return {key:min(values,key=lambda alg:Fraction(*values[alg])) for key,values in totals.items()}


def select(key, profile):
    """No extrapolation to a different PD/precision/geometry. Never dispatches."""
    legal=key.candidates()
    choice=profile.get(key)
    if choice not in legal:
        raise ValueError('no compatible measurement for this device and shape')
    return choice,PINS[choice]
