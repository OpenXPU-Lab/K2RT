# SPDX-License-Identifier: Apache-2.0
"""Build the header overlay against a staged Wide or a pinned MAIN45 base."""

import argparse
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
WIDE="daab5e802a95e67108bf0420bf33f0679d2a1570d3f9a83f66a00e9bb42f034a"
MAIN45="bf0fa1aad2937c5be93a44a73d7ccf2aa334fde1e3144eaeda39dd415d6e2a19"
PATCHED="c65a1b3320cbb60a09f1053761b8442d0198978c04616cab5e1293bbf3024c05"


def digest(data):
    return sha256(data).hexdigest()


def canonical(raw):
    body=raw.decode("utf-8").replace("\r\n","\n")
    identity=digest(body.encode())
    if identity==MAIN45:
        # Reconstitute only the Q6 header portion of the published MAIN46
        # native integrate step. This also allows a standalone header test.
        body=body[:body.index("struct Q6KInfo")]+body[body.index("inline void call"):]
        body=body[:body.index("    void submit()")]+body[body.index("};\ninline void input"):]
        start=body.index("    try {")
        end=body.index("    for(unsigned i=0;i<domains;i++)bank[i].get")
        body=body[:start]+'''    k2rt::kl1::StreamBatch stream(bank[0].s);
    for(unsigned i=0;i<domains;i++) {
        const auto &v=bank[i];
        require(v.rows>0);
        call(stream.enqueue_checked(i,v.quant,v.enc.data(),v.enc.size()),"quant");
        call(stream.enqueue_checked(i,v.mat,v.dot.data(),v.dot.size()),"onchip");
    }
    call(stream.complete(),"head wait");
'''+body[end:]
        body='#include "stream_batch.h"\n#include "native_weight.h"\n'+body
    if digest(body.encode())!=WIDE:
        raise ValueError("expected the pinned staged Wide or published MAIN45 Q6 header")
    return body


def build(raw):
    base=canonical(raw)
    if not base.endswith("}\n}\n") or base.count("inline void run(")!=1:
        raise ValueError("unexpected Q6 namespace or entry")
    base=base.replace("inline void run(","inline void run_default(",1)[:-2]
    includes="#include <chrono>\n#include <cstdio>\n#include <cstdlib>\n"
    patched=(includes+base+(HERE/"run.inc").read_text(encoding="utf-8")+"}\n").encode()
    if digest(patched)!=PATCHED:
        raise ValueError("diagnostic header differs from the reviewed candidate")
    return patched


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("new_header",type=Path)
    a=p.parse_args()
    patched=build(a.source.read_bytes())
    with a.new_header.open("xb") as out:
        out.write(patched)


if __name__=="__main__":
    main()
