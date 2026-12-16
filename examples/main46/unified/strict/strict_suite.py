# SPDX-License-Identifier: Apache-2.0
"""Independent exact-length prompt intervention for the original ladder runner."""
import re
from hashlib import sha256
import json

FIXTURES = {
    ("field", 128): ("Atlas", "basalt", "shale", "amber", "onyx"),
    ("field", 512): ("Harbor", "willow", "hazel", "copper", "nickel"),
    ("station", 128): ("Registry", "otter", "badger", "linen", "velvet"),
    ("station", 512): ("Ledger", "spruce", "larch", "quartz", "agate"),
}
GROUPS = ("field", "station")
STYLES = ("control", "explicit")
CONTROL = "Report only the opening and closing codes for the requested entry, in that order."
EXPLICIT = (CONTROL + " Reply with exactly the two code words separated by one space."
            " Omit labels and explanation.")


def common_prefix(left, right):
    return next((i for i, (a,b) in enumerate(zip(left,right)) if a!=b), min(len(left),len(right)))


def slots(targets):
    return [(f"{group}-ctx{length}-{role}",length,role)
            for group in GROUPS for length in targets for role in ("cold","reuse")]


def pair(model, length, group, filler, encode, request_body, cap):
    header, head_a, head_b, tail_a, tail_b = FIXTURES[group,length]
    opening = f"{header} FIELD ARCHIVE\nOpening codes: A={head_a}, B={head_b}.\n"
    closing = f"\nClosing codes: A={tail_a}, B={tail_b}.\n"
    words = filler.split()
    prompts = {"control":CONTROL, "explicit":EXPLICIT}

    def make(block, question, pad, mark):
        content = block + f"Requested entry: {mark}.\n" + ((" Notes"*pad + "\n") if pad else "") + question
        return request_body(model,[{"role":"user","content":content}],cap)

    for count in range(len(words), 0, -1):
        block = opening+" ".join(words[:count])+closing
        seed = {k: {mark: len(encode(make(block, pattern, 0, mark)))
                    for mark in "AB"} for k, pattern in prompts.items()}
        if any(n>length for style in seed.values() for n in style.values()):
            continue
        fitted = {}
        for style, pattern in prompts.items():
            result = {}
            for mark in "AB":
                question = pattern
                for pad in range(33):
                    request = make(block,question,pad,mark)
                    ids = encode(request)
                    if len(ids)==length:
                        result[mark] = request,ids
                        break
                    if len(ids)>length:
                        break
                else:
                    continue
            if set(result)==set("AB"):
                fitted[style]=result
        if set(fitted)!=set(prompts):
            continue
        thresholds = {style:common_prefix(mapping["A"][1],mapping["B"][1])
                      for style,mapping in fitted.items()}
        if thresholds["control"] != thresholds["explicit"]:
            raise ValueError("intervention moved the A/B branch token")
        block_sha = sha256(block.encode()).hexdigest()
        for mark in "AB":
            texts = [fitted[style][mark][0]["messages"][0]["content"] for style in STYLES]
            if any(not t.startswith(block) or any(t.count(code)!=1 for code in
                   (head_a,head_b,tail_a,tail_b)) for t in texts):
                raise ValueError("record order or answer text leakage")
            if common_prefix(fitted["control"][mark][1],fitted["explicit"][mark][1]) < length//2:
                raise ValueError("intervention changed the shared record tokens")
        return fitted, {"A":[head_a,tail_a],"B":[head_b,tail_b]}, block_sha
    raise ValueError(f"could not fit both styles of {group} at {length} real tokens")


def cases(model, opts, encode, original_cases, request_body, style):
    if style not in STYLES or opts["ladder_targets"] != [128,512] or opts["ladder_max_new"] != 32:
        raise ValueError("short two-length intervention only")
    source = original_cases(model, opts, encode)
    filler = {}
    for name, req, goal, ids in source:
        if goal["role"]=="cold":
            text = req["messages"][0]["content"]
            filler[goal["prompt_target"]] = text.split("\n",2)[2].split("\nClosing codes:",1)[0]
    previous = []
    output = []
    for group in GROUPS:
        for length in opts["ladder_targets"]:
            variants, answers, block_sha = pair(model,length,group,filler[length],encode,request_body,32)
            chosen = variants[style]
            shared = common_prefix(chosen["A"][1],chosen["B"][1])
            if not length//2 <= shared < length:
                raise ValueError("invalid A/B reusable prefix")
            for mark,role in zip("AB", ("cold","reuse")):
                request,ids = chosen[mark]
                prior = common_prefix(previous,ids)
                if role=="cold" and prior > 16:
                    raise ValueError("different documents unexpectedly share a long prefix")
                goal={"prompt_target":length,"role":role,"answer_words":answers[mark],
                      "prefix_reuse_enabled":opts["prefix_reuse_enabled"],"shared_prefix_tokens":shared,
                      "previous_prefix_tokens":prior,"intervention_style":style,"lexical_group":group,
                      "record_sha256":block_sha,"other_answer_words":answers["B" if mark=="A" else "A"]}
                output.append((f"{group}-ctx{length}-{role}",request,goal,ids))
                previous=ids
    return output


def words(text):
    return re.findall(r"[a-z]+",text.casefold())


def diagnose(text, current, other=()):
    sequence=words(text)
    def ordered(pair):
        if len(pair)!=2 or pair[0] not in sequence:
            return False
        return pair[1] in sequence[sequence.index(pair[0])+1:]
    return {"raw_text":text,"strict_words": sequence==current, "codes_ordered":ordered(current),
            "other_entry_ordered":ordered(other),"other_entry_mentioned":any(x in sequence for x in other)}
