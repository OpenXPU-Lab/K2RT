# SPDX-License-Identifier: Apache-2.0
"""Extend ordered.start.render's staged files with the two-request runner."""
import hashlib
import json
from pathlib import Path
import re

def render_requests(files):
    local = files["local41.py"].decode()
    match = re.findall(r'"-b", "(32|64)", "-ub", "(32|64)"', local)
    if match not in ([("32", "32")], [("64", "64")]):
        raise ValueError("unexpected batch configuration")
    local = local.replace('"-b", "32", "-ub", "32"', '"-b", "64", "-ub", "64"')
    old = '''                run_suite(run, args.api_port, args.timeout + 30, models[0]["id"], receipt,
                          [Path(path) for path in env["PYTHONPATH"].split(os.pathsep)])'''
    new = '''                from ordered_prompts import run_requests
                from measure41 import resource_record
                known = {"engine": receipt["engine_pid"], "strata": receipt["api_pid"]}
                with resource_record(run / "resources.jsonl", known):
                    run_requests(run, args.engine_port, args.timeout + 30, receipt)'''
    if local.count(old) != 1:
        raise ValueError("unexpected m43ord01 request entry")
    local = local.replace(old, new)
    compile(local, "local41.py", "exec")
    updates = {"local41.py": local.encode(),
               "ordered_prompts.py": Path(__file__).with_name("ordered_prompts.py").read_bytes()}
    task = json.loads(files["task.json"])
    task["pins"].update({k: hashlib.sha256(v).hexdigest() for k, v in updates.items()})
    return {**files, **updates, "task.json": json.dumps(task, sort_keys=True).encode()}
