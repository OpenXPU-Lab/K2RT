import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import standard
from gpu_memory import parse_sample
from pair_serving import compare


class StandardProtocol(unittest.TestCase):
    def test_paired_output(self):
        plan=standard.make_plan("q3",2,2,1,1)
        rows=[dict(id=0,prompt_len=2,output_tokens=2,output_ids=[4,9],sent=.5,first_token=1.,finished=1.5)]
        run=dict(server_version=plan["vllm"],local_assets=standard.LOCK["models"]["q3"]["files"],
                 requests=rows,metrics=standard.metrics(rows,1.25))
        with tempfile.TemporaryDirectory() as tmp:
            a,b=[Path(tmp)/n for n in ("one","two")]
            for p in (a,b):
                p.mkdir()
                (p/"requests.json").write_text(json.dumps(plan))
                (p/"results.json").write_text(json.dumps(run))
            self.assertEqual(compare(a,b)["matching_requests"],1)
            rows[0]["output_ids"][1]=10
            (b/"results.json").write_text(json.dumps(run))
            self.assertEqual(compare(a,b)["first_differences"][0]["first_index"],1)
            plan["prompts"][0].reverse()
            (b/"requests.json").write_text(json.dumps(plan))
            with self.assertRaises(ValueError):compare(a,b)

    def test_memory_accounting(self):
        gpu="GPU-a, NVIDIA L4, 580.95.05, 100, 2048\n"
        procs="GPU-a, 3, 55\nGPU-a, 7, 2\nGPU-b, 3, 55\n"
        row=parse_sample("GPU-a",{3},gpu,procs)
        self.assertEqual(row["worker_bytes"],55*1048576)
        self.assertEqual(row["other_pids"],[7])
        for bad in (procs.replace("55","[N/A]"),procs.replace("GPU-a, 3","GPU-c, 3"),procs+procs):
            with self.assertRaises(ValueError):parse_sample("GPU-a",{3},gpu,bad)

    def test_workload_and_assets(self):
        a=standard.make_plan("q3",12,7,1,2)
        b=standard.make_plan("q25",12,7,1,2)
        self.assertEqual(a["prompts"],b["prompts"])
        with self.assertRaises(ValueError):standard.make_plan("q3",12,7,3,2)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"config.json").write_bytes(b"{}")
            (d/"model.safetensors").write_bytes(b"sample")
            files={"config.json":hashlib.sha1(b"blob 2\0{}").hexdigest(),
                   "model.safetensors":hashlib.sha256(b"sample").hexdigest()}
            self.assertEqual(standard.check_snapshot(d,{"files":files}),files)
            (d/"extra.safetensors").touch()
            with self.assertRaises(ValueError):standard.check_snapshot(d,{"files":files})

    def test_stream(self):
        body={"prompt":[2200,2201],"max_tokens":2}
        for error in ("","prompt","token","short","finish","done"):
            first={"index":0,"prompt_token_ids":body["prompt"] if error!="prompt" else [9,9],"token_ids":[3]}
            last={"index":0,"finish_reason":"length" if error!="finish" else "stop",
                  "token_ids":[] if error=="short" else [True if error=="token" else 4]}
            events=[{"choices":[first]},{"choices":[last]},
                    {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}]
            raw=b"".join(b"data: "+json.dumps(row).encode()+b"\n\n" for row in events)
            if error!="done":raw+=b"data: [DONE]\n"
            with tempfile.TemporaryDirectory() as tmp, patch.object(standard,"urlopen",return_value=io.BytesIO(raw)):
                if error:
                    with self.assertRaises(ValueError):standard.run_one("http://offline.invalid",body,0,Path(tmp))
                else:self.assertEqual(standard.run_one("http://offline.invalid",body,0,Path(tmp))["output_ids"],[3,4])

    def test_phase_counters(self):
        def snapshot(values):
            names=("request_prefill_time_seconds_count","request_prefill_time_seconds_sum","prompt_tokens_total","prompt_tokens_cached_total")
            return standard.phase_counters("\n".join('vllm:'+n+'{engine="0",model_name="q3"} '+str(v)
                    for n,v in zip(names,values)),"q3")
        rows=[{"prompt_len":128}]
        before=snapshot([1,1,128,0])
        after=snapshot([2,1.5,256,0])
        self.assertEqual(standard.phase_rate(before,after,rows,1),256)
        self.assertIsNone(standard.phase_rate(before,after,rows,2))
        for wrong in ([3,1.5,256,0],[2,1.5,256,1],[2,1,256,0],[2,1.5,255,0]):
            self.assertIsNone(standard.phase_rate(before,snapshot(wrong),rows,1))


if __name__=="__main__":
    unittest.main()
