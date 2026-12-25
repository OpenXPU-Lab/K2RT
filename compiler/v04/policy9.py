"""Local ABBA evidence policy for ordered programs. Hardware admission stays separate."""
from hashlib import sha256
import json
from statistics import median

def key(*,pd,device,image,program,layout):
    """device includes the device binding, driver, XRE, provider and calibration scope."""
    if pd not in (0,1) or not all(isinstance(b,str) and b for b in (device,image,layout)):
        raise ValueError('missing profile identity')
    return sha256(json.dumps([pd,device,image,program,layout],separators=(',',':'),
                             allow_nan=False,sort_keys=True).encode()).hexdigest()

def calibrate(signature, arms):
    """Only verified outputs with identical shapes and offsets are eligible."""
    if [x['placement'] for x in arms]!=['main','workspace','workspace','main']:
        raise ValueError("ABBA required")
    if any(x['key']!=signature or x['verified'] is not True or
           type(x['stage_ns']) is not int or x['stage_ns']<0 or len(x['samples_ns'])!=4
           or any(type(t) is not int or t<=0 for t in x['samples_ns']) for x in arms):
        raise ValueError("incomplete calibration")
    return dict(key=signature,arms=[(arm['stage_ns'],arm['samples_ns'][0],median(arm['samples_ns'][1:]))
                                   for arm in arms])

def choose(profile,signature,replays):
    """Cost includes setup, first replay and subsequent replays. Ties stay on HBM."""
    if not isinstance(replays,int) or isinstance(replays,bool) or replays<1:raise ValueError('positive replay count')
    if profile is None or profile.get('key')!=signature:return 'main'
    values=profile['arms']
    if len(values)!=4 or any(len(row)!=3 or any(type(v) is not int or v<0 for v in row) for row in values):
        raise ValueError('invalid replay model')
    a,b,c,d=[setup+first+hot*(replays-1) for setup,first,hot in values]
    return 'workspace' if b<a and c<d else 'main'
