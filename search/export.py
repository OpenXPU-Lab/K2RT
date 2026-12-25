# SPDX-License-Identifier: Apache-2.0
"""Link a published, redacted FW17 archive to an exact resident program."""
import json

from compiler.kl1_export import _program, _shards
from compiler.platform import replay_fw17, routes
from compiler.portfolio import check


def replay(archive, program):
    """Return the calls for each historical placement, without any live key."""
    check(type(archive) is bytes and routes.digest(archive)==
          "6ad05f2477a60c0833dad74ac50b2a44974545a35cc154c690cd3ff640abc5c7",
          "unrecognized FW17 archive")
    doc = json.loads(archive)
    key = doc["key"]
    nodes,dims,slots = _program(program,key)
    checked = replay_fw17.replay(doc)
    hardware = "archive:"+doc["source"]["calibration"]
    return {count:_shards(key,nodes,dims,slots,
                          dict(route=w["selected"],objective=w["objective"]),hardware)
            for count,w in checked["workloads"].items()}
