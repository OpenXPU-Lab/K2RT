# SPDX-License-Identifier: Apache-2.0
"""Compose a new ladder protocol without altering the historical acceptance."""
import ast
from hashlib import sha256
import json
from pathlib import Path

from strict_suite import STYLES

HERE = Path(__file__).resolve().parent


def once(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f"unexpected pinned source near {old}")
    return text.replace(old,new)


def source_section(text, name):
    node = next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name==name)
    return ast.get_source_segment(text,node)


def render(files, style, retirement_proof=None):
    if style not in STYLES:
        raise ValueError("unknown intervention")
    original=files["measure41.py"]
    if not isinstance(original, bytes):
        original=original.read_bytes()
    text=original.decode()
    changed=once(text,"    return ladder_cases(model, options, encode)",
        "    import strict_suite\n"
        f"    return strict_suite.cases(model, options, encode, ladder_cases, request_body, {style!r})")
    changed=once(changed,'    return [(name, {"prompt_target": target, "role": part}) for name, target, part in\n'
                '            ladder_slots(options["ladder_targets"])]',
                '    import strict_suite\n'
                '    return [(name, {"prompt_target": target, "role": part}) for name, target, part in\n'
                '            strict_suite.slots(options["ladder_targets"])]')
    for name in ("request_body","assess_case","ladder_cases","extended_summary","run_extended"):
        if source_section(text,name)!=source_section(changed,name):
            raise ValueError(f"historical contract changed: {name}")
    bundle={"measure41.py":changed.encode(),"strict_suite.py":(HERE/"strict_suite.py").read_bytes()}
    task=json.loads(files["task.json"])
    task["strict_intervention"]={"style":style,"legacy_measure_sha256":sha256(original).hexdigest(),
                                 "answer_acceptance":"original assess_case","retirement_proof":retirement_proof}
    task["pins"].update({k:sha256(v).hexdigest() for k,v in bundle.items()})
    return dict(files,**bundle,**{"task.json":json.dumps(task,sort_keys=True).encode()})
