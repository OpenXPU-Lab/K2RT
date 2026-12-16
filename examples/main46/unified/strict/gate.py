# SPDX-License-Identifier: Apache-2.0
"""Frozen lexical acceptance from the historical MAIN42 ladder."""
import ast
from hashlib import sha256
from pathlib import Path
import re


def lexical_words(text):
    return re.findall(r"[a-z]+", text.casefold())


def assess(summary, goal):
    if not all(row["available"] for row in summary["resources"]["processes"].values()):
        return "resource_evidence_unavailable"
    if "content_target" in goal:
        if summary["finish"] != "length" or summary["content_tokens"] != goal["content_target"]:
            return "early_eos" if summary["finish"] == "stop" else "insufficient_content"
    if "prompt_target" in goal:
        if summary["prompt_tokens"] != goal["prompt_target"]:
            return "prompt_length_mismatch"
        if lexical_words(summary["text"]) != goal["answer_words"]:
            return "boundary_answer_mismatch"
        reused = summary["reused_prompt_tokens"]
        if (not goal["prefix_reuse_enabled"] and reused != 0
                or goal["prefix_reuse_enabled"] and goal["role"] == "reuse"
                and not 0 < reused <= goal["shared_prefix_tokens"]
                or goal["role"] == "cold" and reused > goal["previous_prefix_tokens"]):
            return "cache_reuse_mismatch"
    return "passed"


def verify_source(path):
    original = Path(path).read_bytes()
    expected = ast.parse(Path(__file__).read_bytes())
    actual = ast.parse(original)
    old = next(n for n in expected.body if isinstance(n,ast.FunctionDef) and n.name=="assess")
    observed = next(n for n in actual.body if isinstance(n,ast.FunctionDef) and n.name=="assess_case")
    old.name = "assess_case"
    # The only refactor is extracting the exact historical token expression.
    lexical = ast.parse('re.findall(r"[a-z]+", summary["text"].casefold())', mode="eval").body
    class Inline(ast.NodeTransformer):
        def visit_Call(self, node):
            if isinstance(node.func,ast.Name) and node.func.id=="lexical_words":
                return lexical
            return self.generic_visit(node)
    if ast.dump(Inline().visit(old)) != ast.dump(observed):
        raise ValueError("historical strict evaluator AST mismatch")
    return sha256(original).hexdigest()
