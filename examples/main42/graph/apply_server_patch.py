# SPDX-License-Identifier: Apache-2.0
"""Stage the pinned b13326 server source with exact native sampled-token streaming.

The original source anchors are covered by the ggml authors' MIT notice in
licenses/llama.cpp-MIT.txt.
"""

import argparse
import hashlib
from pathlib import Path


BASE_SHA256 = "63b0e2f9de429129f27df04ee4ed92c8539823836e41e126c7c336c72cc3ec44"
EDITS = (
    (
        b"        if (incomplete) {\n            slot.has_next_token = true;\n",
        b"        if (incomplete) {\n"
        b"            // Native token consumers still need this ID before a later piece completes UTF-8.\n"
        b"            if (slot.task->params.stream && slot.task->params.return_tokens &&\n"
        b"                    slot.task->params.res_type == TASK_RESPONSE_TYPE_NONE) {\n"
        b"                result.text_to_send.clear();\n"
        b"                send_partial_response(slot, result, false);\n"
        b"                result.text_to_send = token_str;\n"
        b"            }\n"
        b"            slot.has_next_token = true;\n",
    ),
    (
        b"        } else {\n            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());\n",
        b"        } else if (!is_progress || slot.task->params.res_type != TASK_RESPONSE_TYPE_NONE) {\n"
        b"            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());\n",
    ),
    (
        b"            res->tokens      = llama_tokens{};\n        } else {\n",
        b"            if (slot.task->params.return_tokens && slot.task->params.res_type == TASK_RESPONSE_TYPE_NONE) {\n"
        b"                // Keep the complete ledger for native consumers to validate against partial events.\n"
        b"                res->tokens = std::move(slot.generated_tokens);\n"
        b"            }\n"
        b"        } else {\n",
    ),
)


def transform(raw):
    source = raw.replace(b"\r\n", b"\n")
    if BASE_SHA256 not in {hashlib.sha256(data).hexdigest() for data in (raw, source, source.replace(b"\n", b"\r\n"))}:
        raise ValueError("unexpected b13326 server-context.cpp source")
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError("server edit is missing or ambiguous")
        source = source.replace(before, after, 1)
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = transform(args.source.read_bytes())
    with args.output.open("xb") as stream:
        stream.write(result)
    print(hashlib.sha256(result).hexdigest(), args.output)
