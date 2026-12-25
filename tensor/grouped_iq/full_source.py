"""Derive the T=64 harness from the reviewed T=1 implementation. Image unchanged."""
from pathlib import Path
import sys
from fixture import check,sha
from full_review import PINS_FULL as full
from review import DATA as tile

base=Path(__file__).resolve().parent
out=Path(sys.argv[1])

def emit(name,digest,substitutions):
    data=(base/name).read_bytes()
    check(sha(data)==digest,name)
    text=data.decode("ascii")
    for old,new in substitutions:
        check(old in text,old)
        text=text.replace(old,new)
    (out/name).write_text(text)

emit("single.c","baeef79be11784c3132d266bc7acff3c725de4a404df10187270b0389a12166e",
     [("W=33792, Y=1024","W=2162688, Y=65536"),('"iq2"','"iq2full"')]+list(zip(tile,full)))
emit("mock.c","0d0f59731a9e73c9d2cd9661829ca132c9fca54ddb82d0ead61babc22436bc0c",
     [("33920 && size[3]==1152","2162816 && size[3]==65664")])
emit("test_host.py","d91a9c693a59699921711ad84d06c507f54f1b840d0f26a10e594fa43a8e2585",
     [('"iq2"','"iq2full"'),('"k2rt-iq2"','"k2rt-iq2-full"'),("verify_iq","verify_full")])
(out/"verify_full.py").write_bytes((base/"verify_full.py").read_bytes())
