"""Bind one vLLM 0.30 scheduler row to an offline K2RT resident KL1 step."""
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

VLLM_VERSION = "0.30.0"
MODEL_SHA = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
VOCABULARY = 130560
KV_BYTES_PER_POSITION = 42 * 2 * 2 * 128 * 4
KV_ROW_BYTES = 2 * 128 * 4
PAGE_POSITIONS = 16
PAGE_BYTES = PAGE_POSITIONS * KV_ROW_BYTES


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class PageZero:
    block: int
    logical_start: int
    pd: int
    name: str
    bank: int
    offset: int
    size: int


@dataclass(frozen=True)
class BoundStep:
    request_id: str
    step_index: int
    history: tuple[int, ...]
    positions: tuple[int, ...]
    tokens: tuple[int, ...]
    block_ids: tuple[int, ...]
    new_blocks: tuple[int, ...]
    scheduler_write_slots: tuple[int, ...]
    dense_k2rt_slots: tuple[int, ...]
    kv_retained_bytes: int
    kv_appended_bytes: int
    scheduled_zero_blocks: tuple[int, ...]
    manifest_sha256: str
    tsv: Path
    sha256: str
    graph_plan: str
    page_zeroes: tuple[PageZero, ...] = ()


class Bridge:
    """A read-only plan binder for single-owner, dense, contiguous KV state."""

    @classmethod
    def from_installed_vllm(cls, manifest):
        require(version("vllm") == VLLM_VERSION, "vLLM version is outside the pinned contract")
        from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
        from vllm.v1.worker.block_table import BlockTable
        from vllm.v1.worker.gpu_input_batch import InputBatch

        return cls(manifest, SchedulerOutput, NewRequestData, CachedRequestData, BlockTable, InputBatch)

    def __init__(self, manifest, scheduler_type, new_type, cached_type, block_table_type, input_batch_type):
        self.scheduler_type = scheduler_type
        self.new_type = new_type
        self.cached_type = cached_type
        self.block_table_type = block_table_type
        self.input_batch_type = input_batch_type
        self.manifest = Path(manifest).resolve()
        self.directory = self.manifest.parent
        raw = self.manifest.read_bytes()
        self.manifest_sha256 = sha256(raw).hexdigest()
        plan = json.loads(raw)
        require(plan["schema"] == "k2rt.kl1.offline.v03" and plan["device_enabled"] is False
                and plan["weights_sha256"] == MODEL_SHA, "unexpected or enabled K2RT plan")
        self.steps = {}
        self.capacity = plan["placement"]["kv_tokens"]
        require(type(self.capacity) is int and 0 < self.capacity <= 131072, "invalid K2RT KV capacity")
        past = 0
        for index, step in enumerate(plan["steps"]):
            t, p = (step["symbols"][name] for name in ("T", "P"))
            require(type(t) is int and type(p) is int and 1 <= t <= 28
                    and p == past and t + p <= self.capacity and step["covered"] == 675,
                    "unsupported or discontinuous K2RT plan")
            name = step["file"]
            require(name == f"step-{index:02d}.tsv", "unexpected K2RT command filename")
            self.steps[(t, p)] = (index, step)
            past += t
        require(self.steps, "no K2RT plan steps")

    def bind_input_batch(self, scheduler, input_batch, previous=None, *, device=False):
        """Read the scheduler-selected row from vLLM's CPU InputBatch buffers."""
        require(device is False, "entity device execution is on hold")
        require(isinstance(scheduler, self.scheduler_type) and isinstance(input_batch, self.input_batch_type),
                "vLLM scheduler or input batch type mismatch")
        require(previous is None or isinstance(previous, BoundStep), "invalid previous K2RT step")
        require(input_batch.num_reqs == len(scheduler.num_scheduled_tokens) == 1
                and len(input_batch.block_table.block_tables) == 1, "unsupported worker request or KV group count")
        request, = scheduler.num_scheduled_tokens
        row = input_batch.req_id_to_index.get(request)
        ids, count, computed = (input_batch.token_ids_cpu, input_batch.num_tokens_no_spec,
                                input_batch.num_computed_tokens_cpu)
        table = input_batch.block_table[0]
        require(type(row) is int and ids.ndim == 2 and ids.dtype == np.int32 and 0 <= row < ids.shape[0]
                and count.dtype == computed.dtype == np.int32 and count.shape == computed.shape == (ids.shape[0],),
                "invalid vLLM input batch buffers")
        p = 0 if previous is None else len(previous.history)
        t = scheduler.num_scheduled_tokens[request]
        require(type(t) is int and 0 < t and int(computed[row]) == p
                and int(count[row]) == p + t <= ids.shape[1], "worker and scheduler token accounting differ")
        return self.bind(scheduler, table, row, ids[row, :p + t].tolist(), previous, device=device)

    def bind(self, scheduler, table, row_idx, worker_token_ids, previous=None, *, device=False):
        require(device is False, "entity device execution is on hold")
        require(isinstance(scheduler, self.scheduler_type) and isinstance(table, self.block_table_type)
                and isinstance(scheduler.scheduled_cached_reqs, self.cached_type),
                "vLLM scheduler or block table type mismatch")
        require(type(row_idx) is int and 0 <= row_idx < table.max_num_reqs
                and table.dcp_world_size == table.pcp_world_size == 1 and not table.use_hybrid_blocks
                and table.blocks_per_kv_block == 1 and table.block_size == table.kv_cache_block_size == 16,
                "unsupported vLLM block table geometry")
        require(not any((scheduler.scheduled_spec_decode_tokens, scheduler.scheduled_encoder_inputs,
                         scheduler.free_encoder_mm_hashes, scheduler.finished_req_ids, scheduler.preempted_req_ids,
                         scheduler.has_structured_output_requests, scheduler.pending_structured_output_tokens,
                         scheduler.num_invalid_spec_tokens, scheduler.kv_connector_metadata, scheduler.ec_connector_metadata,
                         scheduler.ec_manager_metadata, scheduler.kv_connector_block_state, scheduler.kv_cache_block_copies,
                         scheduler.block_table_updates, scheduler.num_spec_tokens_to_schedule, scheduler.has_sync_kv_loads)),
                "unsupported scheduler feature")
        widths = scheduler.num_scheduled_tokens
        require(len(widths) == 1, "one active vLLM request per resident plan is required")
        request, t = next(iter(widths.items()))
        require(type(request) is str and request and type(t) is int and t > 0
                and scheduler.total_num_scheduled_tokens == t, "invalid scheduler token accounting")
        fresh, cached = scheduler.scheduled_new_reqs, scheduler.scheduled_cached_reqs
        if previous is None:
            require(len(fresh) == 1 and isinstance(fresh[0], self.new_type) and not cached.req_ids,
                    "a single new vLLM request is required")
            new = fresh[0]
            require(new.req_id == request and new.num_computed_tokens == 0 and new.prompt_token_ids is not None
                    and len(new.prompt_token_ids) == t and not any((new.mm_features, new.lora_request,
                        new.pooling_params, new.prompt_embeds is not None, new.prompt_is_token_ids,
                        new.prefill_token_ids is not None and new.prefill_token_ids != new.prompt_token_ids)),
                    "unsupported new request or reused prompt")
            require(tuple(new.prompt_token_ids) == tuple(worker_token_ids), "vLLM worker prompt differs")
            p, owned, block_groups = 0, (), new.block_ids
        else:
            require(isinstance(previous, BoundStep) and previous.request_id == request and not fresh
                    and cached.req_ids == [request] and not cached.resumed_req_ids
                    and not cached.new_token_ids and not cached.all_token_ids
                    and len(cached.new_block_ids) == len(cached.num_computed_tokens)
                    == len(cached.num_output_tokens) == 1, "unsupported cached request transition")
            p = cached.num_computed_tokens[0]
            require(type(p) is int and p == len(previous.history) and t == 1
                    and type(cached.num_output_tokens[0]) is int
                    and cached.num_output_tokens[0] == previous.step_index + 1
                    and previous.history == tuple(worker_token_ids[:p]),
                    "vLLM retained request history differs")
            owned = previous.block_ids
            block_groups = cached.new_block_ids[0]

        require(len(worker_token_ids) == p + t
                and all(type(tok) is int and 0 <= tok < VOCABULARY for tok in worker_token_ids),
                "invalid contiguous worker input")
        require((t, p) in self.steps, f"missing K2RT step T={t} P={p}")
        step_index, step = self.steps[(t, p)]
        require(step_index == (0 if previous is None else previous.step_index + 1),
                "reordered K2RT steps")
        require(block_groups is None or (type(block_groups) is tuple and len(block_groups) == 1
                and type(block_groups[0]) is list), "one standard KV cache group is required")
        allocated = tuple(block_groups[0]) if block_groups is not None else ()
        block_ids = owned + allocated
        page_width = (p + t + table.block_size - 1) // table.block_size
        require(len(block_ids) == page_width and len(set(block_ids)) == page_width
                and all(type(block) is int and 0 < block < 2**31 for block in block_ids),
                "incomplete or invalid vLLM KV block ownership")
        require(len(scheduler.num_common_prefix_blocks) <= 1
                and all(type(n) is int and 0 <= n <= len(owned) for n in scheduler.num_common_prefix_blocks),
                "invalid common prefix metadata")
        table_array = table.get_numpy_array()
        require(table_array.dtype == np.int32 and table_array.ndim == 2
                and table_array.shape[0] == table.max_num_reqs and table_array.shape[1] >= page_width
                and table.num_blocks_per_row[row_idx] == page_width
                and tuple(int(block) for block in table_array[row_idx, :page_width]) == block_ids,
                "worker block table disagrees with scheduler")
        zeros = tuple(scheduler.new_block_ids_to_zero or ())
        require(len(zeros) == len(set(zeros)) and all(type(block) is int and block in allocated for block in zeros),
                "vLLM zero request targets an unowned or retained KV block")
        positions = tuple(range(p, p + t))
        physical = tuple(block_ids[pos // table.block_size] * table.block_size + pos % table.block_size
                         for pos in positions)
        tsv = self.directory / step["file"]
        data = tsv.read_bytes()
        require(data.startswith(b"K2RT-V03-PLAN\t1\n") and sha256(data).hexdigest() == step["sha256"],
                "K2RT command stream identity mismatch")
        return BoundStep(request, step_index, tuple(worker_token_ids), positions,
                         tuple(worker_token_ids[p:p + t]), block_ids, allocated, physical, positions,
                         p * KV_BYTES_PER_POSITION, t * KV_BYTES_PER_POSITION,
                         zeros, self.manifest_sha256, tsv, step["sha256"], step["graph_plan"])


class WorkerSequence:
    """Preflight vLLM input rows against the next step of an explicitly owned native sequence."""

    def __init__(self, bridge, native, session, expected_manifest_sha256):
        from backends.kl1.v03.native import Native, Sequence

        require(isinstance(bridge, Bridge) and isinstance(native, Native)
                and bridge.manifest_sha256 == expected_manifest_sha256, "unapproved native manifest or owner")
        self.bridge = bridge
        self.previous = None
        self.sequence = Sequence(native, session, bridge.manifest, expected_manifest_sha256, MODEL_SHA)

    def preflight(self, scheduler, input_batch):
        bound = self.bridge.bind_input_batch(scheduler, input_batch, self.previous)
        sequence = self.sequence
        require(not sequence.blocked and sequence.index == bound.step_index < len(sequence.plans)
                and sequence.committed == bound.positions[0], "native sequence or committed prefix differs")
        t, p, _, _, _, history = sequence.steps[sequence.index]
        require((t, p) == (len(bound.tokens), bound.positions[0])
                and bound.manifest_sha256 == self.bridge.manifest_sha256
                and sha256(bound.tsv.read_bytes()).hexdigest() == bound.sha256, "native plan step identity differs")
        if not bound.scheduled_zero_blocks:
            return bound
        starts = []
        for block in bound.scheduled_zero_blocks:
            start = bound.block_ids.index(block) * PAGE_POSITIONS
            require(block in bound.new_blocks and p <= start < p + t
                    and start + PAGE_POSITIONS <= self.bridge.capacity,
                    "page zero would touch committed positions or exceed the reservation")
            starts.append((block, start))
        names = {f"layer{layer}.{kind}_cache" for layer in range(42) for kind in ("k", "v")}
        require(len(history) == len(names) and {name for _, name in history} == names,
                "page zero requires all 84 cache owners")
        extent = self.bridge.capacity * KV_ROW_BYTES
        writes = []
        for pd in (0, 1):
            owned = sorted((view, name) for (owner, name), view in history.items() if owner == pd)
            arena = int(sequence.arenas[pd][1])
            require(len(owned) * extent == arena, "cache owner arena does not match the reserved capacity")
            for index, ((bank, base, active), name) in enumerate(owned):
                require(bank == 1 and base == index * extent and active == (p + t) * KV_ROW_BYTES,
                        "page zero cannot resolve a unique local cache reservation")
                for block, start in starts:
                    off = base + start * KV_ROW_BYTES
                    require(off >= base + p * KV_ROW_BYTES and off + PAGE_BYTES <= min(base + extent, arena),
                            "page zero exceeds a cache reservation")
                    writes.append(PageZero(block, start, pd, name, bank, off, PAGE_BYTES))
        require(len(writes) == len(names) * len(starts), "page zero owner count differs")
        return replace(bound, page_zeroes=tuple(writes))

    def append(self, scheduler, input_batch, *, dry_run=True):
        """Default to a side-effect-free check. A prepared provider owns any future submission."""
        require(type(dry_run) is bool, "invalid native dry-run option")
        if dry_run:
            return self.preflight(scheduler, input_batch)
        sequence = self.sequence
        try:
            bound = self.preflight(scheduler, input_batch)
            require(sequence.session is not None and bool(sequence.session)
                    and sequence.images_bound and sequence.weights_loaded,
                    "a separately admitted and prepared native provider is required")
            sequence.blocked = True
            if bound.page_zeroes:
                zero = bytes(PAGE_BYTES)
                for write in bound.page_zeroes:
                    sequence.upload(write.pd, [write.bank, write.offset, write.size], zero)
            sequence.blocked = False
            result = sequence.append(bound.tokens)
        except BaseException:
            sequence.blocked = True
            raise
        self.previous = bound
        return result

    def close(self):
        """Free the decoded plans. Session and device lifecycle stay with their owner."""
        self.sequence.free_plans()
