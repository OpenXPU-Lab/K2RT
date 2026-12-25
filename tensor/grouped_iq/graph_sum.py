"""Check the actual activation graph's router and reduction. No historic scores permitted."""
import math,struct
from hashlib import sha256

def reduce_slots(scores,y):
    if len(scores)!=32 or len(y)!=65536:raise ValueError("route extents")
    f=lambda x:struct.unpack("<f",struct.pack("<f",x))[0]
    merged=[0.]*2048
    weighted=bytearray()
    for i,score in enumerate(struct.unpack("<8f",scores)):
        if not math.isfinite(score):raise ValueError("nonfinite route")
        row=struct.unpack_from("<2048f",y,8192*i)
        product=[f(score*x) for x in row]
        weighted+=struct.pack("<2048f",*product)
        merged=product if not i else [f(a+b) for a,b in zip(merged,product)]
    return bytes(weighted),struct.pack("<2048f",*merged)

def validate_sum(base):
    read=lambda n:(base/(n+".bin")).read_bytes()
    scores,y=read("route"),read("published")
    weighted,merged=reduce_slots(scores,y)
    if y!=read("y") or weighted!=read("weighted") or merged!=read("sum"):
        raise ValueError("GGML downstream differs")
    return dict(route_sha=sha256(scores).hexdigest(),weighted_sha=sha256(weighted).hexdigest(),
                sum_sha=sha256(merged).hexdigest(),weighted_words=16384,sum_words=2048)
