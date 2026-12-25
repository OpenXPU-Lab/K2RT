# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
from copy import deepcopy
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from k2rt_quality import candidate as c, wiki as w


def fixture(tag="l"):
    s=w.read(HERE/"mini-first.json","77028668d4100ae14887efb98b22275485a6697374010631993f18d7d9693105")
    d=s["contract"]
    _,gguf,seq,tokens,vocab,bos,*_=c.P.MODELS[tag]
    d["shape"]=dict(tokens=tokens,vocab=vocab,bos=bos,sequence_sha256=seq)
    chunks=tokens//512
    d["coverage"]=dict(complete_chunks=chunks,tail_tokens=tokens%512,total_scored_targets=255*chunks)
    d["comparison"]="same-gguf"
    for a in d["arms"].values():
        a["model"]=gguf
    d["arms"]["candidate"]["executable"]="4"*64
    s["contract_sha256"]=w.sha(w.old.encoded(d))
    first=s["shards"].pop()
    for i in (0,*range(1,chunks,12)):
        r=deepcopy(first)
        n=min(12,chunks-i) if i else 1
        r.update(first=i,blocks=n,targets=255*n,positions_sha256=w.sha(f"tsv{i}".encode()),
                 receipt_sha256=w.sha(f"receipt{i}".encode()))
        for k in ("nll_cpu","nll_arm","sq_error_sum","kl_sum","top1_agree"):
            r["stats"][k]*=n
        for pt in r["extremes"].values():
            pt["chunk"]=i
            pt["global_target"]+=512*i
        s["shards"].append(r)
    s.update(complete=True,covered_blocks=chunks,covered_targets=chunks*255,missing_shards=[],
             unscored_targets_in_complete_blocks=257*chunks,accepted_shards=len(s["shards"]),
             expected_shards=len(s["shards"]),full_metrics=w.old.metrics(s["shards"],vocab))
    return s


class Candidate(unittest.TestCase):
    def test_llama(self):
        d=fixture()
        result=c.assess("l",d,d["contract_sha256"])
        self.assertEqual(result["covered"],167025)
        self.assertEqual(result["metrics"]["top1_agreements"],215*655)
        self.assertFalse(result["raw_rechecked"])
        d["shards"].pop()
        d.update(complete=False,missing_shards=[[649,6]],covered_targets=649*255,covered_blocks=649,
                 accepted_shards=55,full_metrics=None)
        self.assertIsNone(c.assess("l",d,d["contract_sha256"])["metrics"])

    def test_reject(self):
        d=fixture()
        for tag,pin in (("m",d["contract_sha256"]),("l","1"*64)):
            with self.assertRaises(ValueError):
                c.assess(tag,d,pin)
        for mutate in (lambda x:x["shards"][0].update(positions_sha256=x["shards"][1]["positions_sha256"]),
                       lambda x:x["full_metrics"].update(ppl_candidate=123.),
                       lambda x:x["contract"]["arms"]["reference"].update(backend="device",gpu_layers=1,device="PD0"),
                       lambda x:x["contract"]["arms"]["candidate"].update(model="1"*64)):
            bad=deepcopy(d)
            mutate(bad)
            bad["contract_sha256"]=w.sha(w.old.encoded(bad["contract"]))
            with self.assertRaises(ValueError):
                c.assess("l",bad,bad["contract_sha256"])


if __name__=="__main__":
    unittest.main()
