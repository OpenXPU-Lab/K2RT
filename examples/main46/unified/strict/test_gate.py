# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from audit import digest, intervention, parse_sse, sha256
from gate import assess
from strict_suite import slots


def event(packet):
    return b"data: "+json.dumps(packet).encode()+b"\n\n"


def raw(text, length, cached):
    finish = {"index":0,"delta":{"content":text},"finish_reason":"stop"}
    return (event({"choices":[finish]}) + event({"choices":[],"usage":{"prompt_tokens":length,
            "completion_tokens":3,"total_tokens":length+3,"prompt_tokens_details":{"cached_tokens":cached}},
            "timings":{"cache_n":cached,"predicted_n":3}})+b"data: [DONE]\n\n")


def fixture(root, style, reuse, poison=False):
    ladder=root/"run/suites/ladder"
    plans, measured={},{}
    for name,length,role in slots((128,512)):
        base=ladder/"cases"/name
        base.mkdir(parents=True)
        answers=["maple","agate"] if role=="cold" else ["hazel","sapphire"]
        goal={"prompt_target":length,"role":role,"answer_words":answers,"other_answer_words":[],
              "intervention_style":style,"prefix_reuse_enabled":reuse,"shared_prefix_tokens":length-40,
              "previous_prefix_tokens":0 if role=="cold" else length-40, "record_sha256":name}
        req={"messages":[{"role":"user","content":name+style}],"max_tokens":32}
        request_sha=sha256(json.dumps(req,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()).hexdigest()
        plans[name]={"request_sha256":request_sha,"goal":goal,"rendered_ids":([1]*length if style=="control" else [2]*length)}
        restored=0 if not reuse or role=="cold" else length-48
        answer=" ".join(answers) if style=="explicit" else "Entry: "+" ".join(answers)
        row={"text":answer,"finish":"stop","prompt_tokens":length,"reused_prompt_tokens":restored,
             "sampled_tokens":3,"sampled_ids":[3,4,5],"resources":{"processes":{"engine":{"available":True}}},
             "goal":goal}
        row["acceptance"]=assess(row,goal)
        measured[name]=row
        (base/"request.json").write_text(json.dumps(req))
        (base/"goal.json").write_text(json.dumps(goal))
        raw_response=raw(answer,length,restored)
        if poison and name=="field-ctx128-cold":
            raw_response=raw("changed",length,restored)
        (base/"raw.sse").write_bytes(raw_response)
    (ladder/"suite-plan.json").write_text(json.dumps({"cases":plans}))
    (ladder/"measurements.json").write_text(json.dumps({"cases":measured}))


class GateTest(unittest.TestCase):
    def test_strict_and_cache_separate(self):
        goal={"prompt_target":128,"role":"reuse","answer_words":["maple","agate"],"prefix_reuse_enabled":True,
              "shared_prefix_tokens":84}
        row={"resources":{"processes":{"engine":{"available":True}}},"prompt_tokens":128,
             "text":"Entry: Maple, Agate","reused_prompt_tokens":0}
        self.assertEqual(assess(row,goal),"boundary_answer_mismatch")
        row["text"]="**Maple**, Agate"
        self.assertEqual(assess(row,goal),"cache_reuse_mismatch")
        row["reused_prompt_tokens"]=32
        self.assertEqual(assess(row,goal),"passed")

    def test_bad_wire(self):
        good=raw("maple agate",128,0)
        self.assertEqual(parse_sse(good)["answer"],"maple agate")
        for bad in (good.replace(b"128",b"0"), good+event({"choices":[]}), good.split(b"data: [DONE]")[0]):
            with self.assertRaises(ValueError):
                parse_sse(bad)

    def test_four_arms_and_tamper(self):
        with TemporaryDirectory() as path:
            root=Path(path)
            paths={f"{style}_{mode}":root/f"{style}_{mode}" for style in ("control","explicit") for mode in ("off","on")}
            for tag,folder in paths.items():
                style,mode=tag.split("_")
                fixture(folder,style,mode=="on")
            args=SimpleNamespace(**paths)
            result=intervention(args,assess,Path(__file__))
            leg=result["paired"]["field-ctx128-reuse"]
            self.assertTrue(leg["explicit_sampled_ids_equal"])
            self.assertTrue(leg["explicit_on"]["cache_contract"])
            self.assertEqual(leg["control_off"]["acceptance"],"boundary_answer_mismatch")
            bad=paths["explicit_off"]/"run/suites/ladder/cases/field-ctx128-cold/raw.sse"
            bad.write_bytes(raw("tampered",128,0))
            with self.assertRaisesRegex(ValueError,"raw SSE answer differs"):
                intervention(args,assess,Path(__file__))


if __name__=="__main__":
    unittest.main()
