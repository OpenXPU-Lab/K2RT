"""Exercise the upstream vLLM 0.30 host metadata classes and KL1 plan decoder."""
from argparse import ArgumentParser
import ast
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from functools import cached_property
from hashlib import sha256
import itertools
import json
from pathlib import Path
import sys
import tarfile
from types import ModuleType, SimpleNamespace
from typing import overload
from unittest.mock import Mock

import numpy as np

from .vllm_bridge import Bridge, MODEL_SHA, VLLM_VERSION, WorkerSequence

SDIST_SHA = "5f8f4e890c042ffa1c3e103f81c35e2d96f60a0a175ac43a4adbae7006bef62b"
SOURCES = {
    "output": ("vllm.v1.core.sched.output", ("NewRequestData", "CachedRequestData",
                "ScheduledEncoderInputStats", "KVConnectorBlockState", "SchedulerOutput")),
    "blocks": ("vllm.v1.core.kv_cache_utils", ("KVCacheBlock",)),
    "manager": ("vllm.v1.core.kv_cache_manager", ("KVCacheBlocks",)),
    "table": ("vllm.v1.worker.block_table", ("SlotMappingMode", "BlockTable", "MultiGroupBlockTable")),
    "scheduler": ("vllm.v1.core.sched.scheduler", ("Scheduler._make_cached_request_data",)),
    "batch": ("vllm.v1.worker.gpu_input_batch", ("InputBatch",)),
}


def digest(path):
    hasher = sha256()
    with path.open("rb") as data:
        for part in iter(lambda: data.read(1 << 20), b""):
            hasher.update(part)
    return hasher.hexdigest()


def source_classes(archive):
    if digest(archive) != SDIST_SHA:
        raise ValueError("vLLM source archive identity mismatch")
    identity, modules = {}, {}
    def no_mm(mm_features, _computed, *, uses_mrope):
        if mm_features or uses_mrope:
            raise ValueError("the isolated CPU metadata replay accepts text-only input")
        return mm_features

    with tarfile.open(archive, "r:gz") as sources:
        for role, (module_name, names) in SOURCES.items():
            path = f"vllm-{VLLM_VERSION}/{module_name.replace('.', '/')}.py"
            raw = sources.extractfile(path).read()
            tree = ast.parse(raw, filename=path)
            definitions = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
            selected = []
            for name in names:
                cls, _, method = name.partition(".")
                if method:
                    matching = [node for node in definitions[cls].body
                                if isinstance(node, ast.FunctionDef) and node.name == method]
                    if len(matching) != 1:
                        raise ValueError("pinned upstream scheduler method differs")
                    selected.append(matching[0])
                else:
                    selected.append(definitions[cls])
            namespace = ModuleType(module_name)
            sys.modules[module_name] = namespace
            namespace.__dict__.update(dict(dataclass=dataclass, field=field, cached_property=cached_property,
                Enum=Enum, overload=overload, itertools=itertools, np=np, strip_covered_mm_data=no_mm))
            if role == "scheduler":
                namespace.CachedRequestData = modules["output"].CachedRequestData
            future_annotations = ast.parse("from __future__ import annotations").body[0]
            body = ast.fix_missing_locations(ast.Module(body=[future_annotations,*selected], type_ignores=[]))
            exec(compile(body, path, "exec"), namespace.__dict__)
            modules[role] = namespace
            identity[path] = {"sha256": sha256(raw).hexdigest(), "definitions": dict(zip(names,
                                [node.lineno for node in selected]))}
    return modules, identity


def replay(args):
    modules, identities = source_classes(args.sdist)
    upstream, table_source = modules["output"], modules["table"]
    bridge = Bridge(args.plan, upstream.SchedulerOutput, upstream.NewRequestData,
                    upstream.CachedRequestData, table_source.BlockTable, modules["batch"].InputBatch)
    block_table = table_source.BlockTable.__new__(table_source.BlockTable)
    block_table.max_num_reqs = 2
    block_table.block_size = block_table.kv_cache_block_size = 16
    block_table.blocks_per_kv_block = block_table.pcp_world_size = block_table.dcp_world_size = 1
    block_table.use_hybrid_blocks = False
    block_table.num_blocks_per_row = np.zeros(2, np.int32)
    block_table.block_table = SimpleNamespace(np=np.zeros((2, 16), np.int32))
    tables = table_source.MultiGroupBlockTable.__new__(table_source.MultiGroupBlockTable)
    tables.block_tables = [block_table]
    input_batch = modules["batch"].InputBatch.__new__(modules["batch"].InputBatch)
    input_batch.block_table = tables
    input_batch.req_id_to_index = {"minicpm5": 1}
    input_batch.token_ids_cpu = np.full((2, 256), -1, np.int32)
    input_batch.num_tokens_no_spec = np.zeros(2, np.int32)
    input_batch.num_computed_tokens_cpu = np.zeros(2, np.int32)
    scheduler_state = SimpleNamespace(use_pp=False, scheduler_config=SimpleNamespace(async_scheduling=False),
                                      use_v2_model_runner=False, prev_step_scheduled_req_ids={"minicpm5"})
    fixture = json.loads(args.reference.read_bytes())
    plan_sha = digest(args.plan)
    receipt = None
    if args.host_receipt:
        receipt = json.loads(args.host_receipt.read_bytes())
        if not (receipt["pass"] is True and receipt["physical_submissions"] == 0
                and receipt["checkpoint"] == MODEL_SHA == fixture["weights_sha256"]
                and receipt["plan_sha256"] == plan_sha and len(receipt["calls"]) == len(fixture["calls"])):
            raise ValueError("same-source execution receipt does not match the bound plan")
    previous, results, negative = None, [], []
    history = []
    decoder = native = None
    if args.decoder:
        from ctypes import CDLL
        from backends.kl1.v03.native import Native
        from examples.kl1_graph.replay import verify_binding

        decoder = CDLL(str(args.decoder.resolve()))
        native = Native(args.decoder)

    def rejects(label, sched, ids, old, *, row=1, **options):
        try:
            bridge.bind(sched, block_table, row, ids, old, **options)
        except ValueError as exc:
            negative.append(dict(case=label, reason=str(exc)))
        else:
            raise ValueError(f"negative test accepted: {label}")

    for index, record in enumerate(fixture["calls"]):
        p, ids = record["past"], record["inputs"]
        history.extend(ids)
        req = SimpleNamespace(request_id="minicpm5", num_computed_tokens=p, num_output_tokens=index,
                              num_output_placeholders=0, prompt_token_ids=fixture["prompt"], mm_features=[],
                              sampling_params=None, pooling_params=None, lora_request=None, prompt_embeds=None,
                              prompt_is_token_ids=None)
        block_delta = [23, 7] if p == 0 else [91] if p == 32 else []
        blocks = modules["manager"].KVCacheBlocks(([modules["blocks"].KVCacheBlock(id_)
                                                    for id_ in block_delta],))
        widths = {req.request_id: len(ids)}
        if index == 0:
            fresh = [upstream.NewRequestData.from_request(req, blocks.get_block_ids())]
            cached = upstream.CachedRequestData.make_empty()
            block_table.add_row(fresh[0].block_ids[0], 1)
        else:
            fresh = []
            cached = modules["scheduler"]._make_cached_request_data(
                scheduler_state, [req], [], widths, {}, {req.request_id: blocks})
            assert cached.is_context_phase(req.request_id) is False
            if cached.new_block_ids[0] is not None:
                block_table.append_row(cached.new_block_ids[0][0], 1)
        scheduled = replace(upstream.SchedulerOutput.make_empty(), scheduled_new_reqs=fresh,
                            scheduled_cached_reqs=cached, num_scheduled_tokens=widths,
                            total_num_scheduled_tokens=len(ids), num_common_prefix_blocks=[0],
                            new_block_ids_to_zero=block_delta or None)
        input_batch.token_ids_cpu[1, :len(history)] = history
        input_batch.num_tokens_no_spec[1] = len(history)
        input_batch.num_computed_tokens_cpu[1] = p
        step = bridge.bind_input_batch(scheduled, input_batch, previous)
        if index == 0:
            input_batch.num_computed_tokens_cpu[1] = 1
            try:
                bridge.bind_input_batch(scheduled, input_batch, previous)
            except ValueError as exc:
                negative.append(dict(case="worker computed token divergence", reason=str(exc)))
            else:
                raise ValueError("mismatched upstream worker count accepted")
            input_batch.num_computed_tokens_cpu[1] = p
        if decoder:
            verify_binding(decoder, step.tsv.read_bytes(), step.sha256)
        row = asdict(step)
        row["tsv"] = step.tsv.name
        row["plan_decoded_by_native_c_ffi"] = decoder is not None
        row["reference_next_token"] = record["next_token"]
        if native is not None:
            owner = WorkerSequence(bridge, native, None, plan_sha)
            try:
                # The dry harness injects the prior fixture's committed position.
                # It performs no prior native append and supplies no provider.
                owner.previous, owner.sequence.index, owner.sequence.committed = previous, index, p
                prepared = owner.append(scheduled, input_batch)
                assert prepared.tokens == tuple(ids) and prepared.sha256 == step.sha256
                assert owner.sequence.committed == p and owner.sequence.index == index and owner.previous is previous
                _, graph_step = bridge.steps[(len(ids), p)]
                expected = {
                    (block, step.block_ids.index(block) * 16, pd, name, 1,
                     offset + step.block_ids.index(block) * 16384, 16384)
                    for block in block_delta for pd, group in enumerate(graph_step["io"])
                    for name, (bank, offset, _) in group.items() if bank == 1
                }
                observed = {(zero.block, zero.logical_start, zero.pd, zero.name, zero.bank, zero.offset, zero.size)
                            for zero in prepared.page_zeroes}
                assert observed == expected and len(prepared.page_zeroes) == len(expected) == len(block_delta) * 84
                row["native_sequence_dry_run"] = {"committed_after": p, "decoded_plans": len(owner.sequence.plans),
                                                   "fixture_prefix": p > 0, "uploads": 0, "submissions": 0,
                                                   "planned_zero_bytes": sum(z.size for z in prepared.page_zeroes)}
                row["page_zeroes"] = [asdict(zero) for zero in prepared.page_zeroes]

                def fails(label, output, **options):
                    try:
                        owner.append(output, input_batch, **options)
                    except (ValueError, OSError) as exc:
                        negative.append(dict(case=label, reason=str(exc)))
                    else:
                        raise ValueError(f"native negative test accepted: {label}")

                if index == 0:
                    # Fail the first Python upload call before entering the C ABI.
                    owner.sequence.session = object()
                    owner.sequence.images_bound = owner.sequence.weights_loaded = True
                    owner.sequence.upload = Mock(side_effect=OSError("injected before native upload"))
                    owner.sequence.append = Mock(side_effect=AssertionError("append after zero error"))
                    fails("page-zero upload failure retires owner", scheduled, dry_run=False)
                    assert owner.sequence.blocked and owner.sequence.upload.call_count == 1
                    owner.sequence.append.assert_not_called()
                    assert owner.sequence.committed == 0
                if p == 32:
                    fails("native refuses stale page zero", replace(scheduled, new_block_ids_to_zero=[23]))
                    fails("native refuses unowned page zero", replace(scheduled, new_block_ids_to_zero=[99]))
                    capacity = bridge.capacity
                    try:
                        bridge.capacity = p + len(ids)
                        fails("native refuses zero past reserved capacity", scheduled)
                    finally:
                        bridge.capacity = capacity
                    fails("native provider gate", scheduled, dry_run=False)
                    assert owner.sequence.blocked
            finally:
                owner.close()
        if receipt:
            observed = receipt["calls"][index]
            _, compiled = bridge.steps[(len(ids), p)]
            if not (observed["tokens"] == len(ids) and observed["past"] == p
                    and observed["next_token"] == record["next_token"]
                    and sum(observed["launches"]) == sum(compiled["launch_counts"].values())
                    and observed["copy_bytes"] == sum(h["logical_bytes"] for h in compiled["handoffs"])):
                raise ValueError("same-source execution counter or greedy token differs")
            row["matched_same_source_execution"] = {
                "launches": observed["launches"], "logical_copy_bytes": observed["copy_bytes"],
                "greedy_token": observed["next_token"],
            }
        results.append(row)

        if index == 0:
            rejects("device gate", scheduled, history, previous, device=True)
            rejects("wrong worker row", scheduled, history, previous, row=0)
            rejects("wrong total token count", replace(scheduled, total_num_scheduled_tokens=3), history, previous)
            rejects("active requests exceed one",
                    replace(scheduled, num_scheduled_tokens={"one": 13, "two": 15}), history, previous)
            rejects("multimodal", replace(scheduled, scheduled_encoder_inputs={req.request_id: [0]}),
                    history, previous)
            rejects("wrong new block table",
                    replace(scheduled, scheduled_new_reqs=[replace(fresh[0], block_ids=([11, 19],))]),
                    history, previous)
        elif index == 1:
            rejects("context preemption", replace(scheduled, preempted_req_ids={req.request_id}), history, previous)
            rejects("different retained tokens", scheduled, [2, *history[1:]], previous)
            rejects("zeroing a retained block", replace(scheduled, new_block_ids_to_zero=[23]), history, previous)
            rejects("changed retained position",
                    replace(scheduled, scheduled_cached_reqs=replace(cached, num_computed_tokens=[p - 1])),
                    history, previous)
            rejects("speculative decode",
                    replace(scheduled, scheduled_spec_decode_tokens={req.request_id: [1]}), history, previous)
        elif p == 32:
            rejects("silent page loss", replace(scheduled, scheduled_cached_reqs=replace(cached, new_block_ids=[None])),
                    history, previous)
        previous = step

    release = [int(i) for i in block_table.get_numpy_array()[1, :block_table.num_blocks_per_row[1]]]
    block_table.clear_row(1)
    assert block_table.num_blocks_per_row[1] == 0 and not np.any(block_table.get_numpy_array()[1])
    args.output.write_text(json.dumps(dict(schema="k2rt.v03.vllm-pinned-metadata/v1", vllm=VLLM_VERSION,
        vllm_sdist_sha256=SDIST_SHA, plan_sha256=plan_sha, sources=identities, actions=results,
        negative=negative, released_block_table_ids=release, device_submissions=0,
        same_source_execution_sha256=digest(args.host_receipt) if args.host_receipt else None,
        host_replay_mode="upstream source definitions in isolation with CPU NumPy backing", upstream_engine_runs=0),
        indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(results)} vLLM scheduler steps, {len(negative)} refusals, {len(release)} released row entries")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("sdist", "plan", "reference", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--host-receipt", type=Path)
    replay(parser.parse_args())
