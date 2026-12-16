# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import ordered_prompts as prompt
from transform import render_requests

class TestRequests(unittest.TestCase):
    def as_owned(self, mutate=lambda body: None, count=46, partial=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root/"service/llama-server.log"
            log.parent.mkdir()
            log.write_bytes(b"startup\n")
            requests = []
            def post(port, timeout, endpoint, body, raw):
                requests.append((endpoint, body))
                if endpoint == "/tokenize":
                    return {"tokens": prompt.NATURAL_IDS if count == 46 else list(range(100,100+count))}
                with log.open("ab") as out:
                    out.write(b"callback" if partial else b"callback\n")
                n=len(body["prompt"])
                result=dict(stop_type="limit", truncated=False, content=" text here",
                            tokens=[73,74], tokens_predicted=2, tokens_evaluated=n,
                            timings=dict(predicted_n=2,cache_n=0,prompt_n=n,prompt_ms=1.25))
                mutate(result)
                return result
            with patch.object(prompt,"post",side_effect=post):
                prompt.run_requests(root, 4000, 2, dict(arm="hybrid",suite="short",reuse_prefix=False))
            self.assertEqual([endpoint for endpoint,_ in requests],["/tokenize","/completion","/completion"])
            full=log.read_bytes()
            for name in ("repeat-1","natural-1"):
                b=json.loads((root/"cases"/name/"boundary.json").read_bytes())
                self.assertEqual(full[b["log_start"]:b["log_end"]],b"callback\n")
                for edge in ("log_start","log_end"):
                    self.assertEqual(hashlib.sha256(full[:b[edge]]).hexdigest(),b[edge+"_sha256"])
            self.assertEqual(requests[1][1]["prompt"],prompt.REPEAT)
            for _,request in requests[1:]:
                self.assertIs(request["cache_prompt"], False)
                self.assertEqual(request["temperature"],0)
                self.assertEqual(request["n_predict"],2)

    def test_normal(self):
        self.as_owned()

    def test_faults(self):
        for f in (lambda: self.as_owned(count=39),lambda: self.as_owned(count=65),
                  lambda: self.as_owned(partial=True),
                  lambda: self.as_owned(lambda r:r["timings"].update(cache_n=1)),
                  lambda: self.as_owned(lambda r:r.update(tokens_predicted=1))):
            with self.assertRaises(ValueError):
                f()

def real_stage(path):
    with ZipFile(path) as stage:
        files={n:stage.read(n) for n in ("local41.py","live41.py","task.json")}
    out=render_requests(files)
    assert '"-b", "64", "-ub", "64"' in out["local41.py"].decode()
    assert out["live41.py"]==files["live41.py"]
    before=json.loads(files["task.json"])
    after=json.loads(out["task.json"])
    for n in ("local41.py","ordered_prompts.py"):
        assert after["pins"].pop(n)==hashlib.sha256(out[n]).hexdigest()
        before["pins"].pop(n,None)
    assert before==after

if __name__=="__main__":
    if len(sys.argv)==2:
        real_stage(Path(sys.argv.pop()))
    unittest.main()
