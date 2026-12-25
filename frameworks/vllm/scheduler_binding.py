"""Bind vLLM 0.30 text scheduler output to typed, separately executable lanes."""

from dataclasses import dataclass, replace
from importlib.metadata import version


VLLM_VERSION = "0.30.0"
UNSUPPORTED = (
    "scheduled_spec_decode_tokens", "scheduled_encoder_inputs", "free_encoder_mm_hashes",
    "scheduled_encoder_input_stats", "preempted_req_ids", "has_structured_output_requests",
    "pending_structured_output_tokens", "num_invalid_spec_tokens", "kv_connector_metadata",
    "has_sync_kv_loads", "ec_connector_metadata", "ec_manager_metadata", "kv_cache_block_copies",
    "block_table_updates", "kv_connector_block_state", "num_spec_tokens_to_schedule",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Limits:
    block_positions: int
    max_block_id: int
    max_positions: int
    max_lanes: int
    max_scheduled_tokens: int
    vocabulary_size: int

    def __post_init__(self):
        require(all(type(value) is int and value > 0 for value in vars(self).values()), "invalid worker limits")
        require(self.max_block_id < 1 << 31 and self.vocabulary_size <= 1 << 31 and
                (self.max_block_id + 1) * self.block_positions <= 1 << 63, "worker block, token or slot ABI overflow")


@dataclass(frozen=True)
class WorkerRow:
    lane: int
    computed: int
    tokens: tuple[int, ...]
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class Page:
    block: int
    logical_start: int
    logical_end: int


@dataclass(frozen=True)
class Lane:
    request_id: str
    generation: int
    worker_lane: int
    query_start: int
    past: int
    token_ids: tuple[int, ...]
    pages: tuple[Page, ...]
    added_blocks: tuple[int, ...]
    scheduler_slots: tuple[int, ...]
    needs_sampling: bool


@dataclass(frozen=True)
class Batch:
    lanes: tuple[Lane, ...]
    retired: tuple[tuple[str, int], ...]
    blocks_to_zero: tuple[int, ...]


@dataclass(frozen=True)
class _State:
    generation: int
    prompt: tuple[int, ...]
    history: tuple[int, ...]
    blocks: tuple[int, ...]
    sampled_count: int = 0
    pending_token: int | None = None


def input_rows(batch, requests, limits):
    """Snapshot official vLLM InputBatch rows after its scheduler state update."""
    tables = batch.block_table.block_tables
    require(len(tables) == 1, "one dense KV group required")
    table = tables[0]
    require(table.block_size == table.kv_cache_block_size == limits.block_positions and
            table.blocks_per_kv_block == table.dcp_world_size == table.pcp_world_size == 1 and
            not table.use_hybrid_blocks, "unsupported worker block geometry")
    ids, counts, completed = batch.token_ids_cpu, batch.num_tokens_no_spec, batch.num_computed_tokens_cpu
    pages = table.get_numpy_array()
    require(all(str(x.dtype) == "int32" for x in (ids, counts, completed, pages)), "worker integer buffers must be int32")
    require(ids.ndim == pages.ndim == 2 and counts.shape == completed.shape == (ids.shape[0],)
            and pages.shape[0] == ids.shape[0], "inconsistent worker storage")
    found = {}
    for request in requests:
        row = batch.req_id_to_index.get(request)
        require(type(row) is int and 0 <= row < min(ids.shape[0], table.max_num_reqs), "scheduled request has no worker row")
        nt, nb = int(counts[row]), int(table.num_blocks_per_row[row])
        require(0 <= nt <= min(ids.shape[1], limits.max_positions) and 0 <= nb <= pages.shape[1], "invalid worker row extent")
        found[request] = WorkerRow(row, int(completed[row]), tuple(map(int, ids[row,:nt])), tuple(map(int, pages[row,:nb])))
    return found


def check_sampling(params):
    """Admit one unmodified greedy token from the separately owned runner."""
    require(params is not None and params.n == 1 and params.temperature == 0, "only n=1 greedy sampling is supported")
    require(params.presence_penalty == params.frequency_penalty == 0 and params.repetition_penalty == 1 and
            params.logprobs is None and params.prompt_logprobs is None and not any(getattr(params, name, None) for name in
                ("structured_outputs", "allowed_token_ids", "logit_bias", "bad_words", "logits_processors", "min_tokens", "extra_args")),
            "unsupported sampling modifiers or requested logprobs")


class SchedulerBinding:
    """Request ledger and typed plan binder; the caller owns execution and KV memory."""

    def __init__(self, limits, scheduler_type, new_type, cached_type):
        self.limits = limits
        self.types = scheduler_type, new_type, cached_type
        self._active, self._pending, self._generation = {}, None, 0

    @classmethod
    def from_installed_vllm(cls, limits):
        require(version("vllm") == VLLM_VERSION, "vLLM identity must be 0.30.0")
        from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

        return cls(limits, SchedulerOutput, NewRequestData, CachedRequestData)

    def prepare_input_batch(self, scheduler, batch):
        return self.prepare(scheduler, input_rows(batch, scheduler.num_scheduled_tokens, self.limits))

    def _tokens(self, values):
        result = tuple(values)
        require(all(type(v) is int and 0 <= v < self.limits.vocabulary_size for v in result), "token outside vocabulary")
        return result

    def _blocks(self, groups):
        if groups is None:
            return ()
        require(type(groups) is tuple and len(groups) == 1 and type(groups[0]) is list, "one KV allocation group required")
        blocks = tuple(groups[0])
        require(all(type(x) is int and 0 < x <= self.limits.max_block_id for x in blocks), "invalid or reserved block ID")
        return blocks

    def prepare(self, scheduler, worker_rows):
        require(self._pending is None, "an admitted batch is already pending")
        sched_type, new_type, cached_type = self.types
        require(isinstance(scheduler,sched_type) and isinstance(scheduler.scheduled_cached_reqs,cached_type), "vLLM output type")
        require(not any(getattr(scheduler,n) for n in UNSUPPORTED) and scheduler.num_common_prefix_blocks in ([], [0]),
                "unsupported speculative, prefix, connector, structured, preempted or multimodal scheduling")
        widths = scheduler.num_scheduled_tokens
        require(widths.keys() == worker_rows.keys() and len(widths) <= self.limits.max_lanes and
                all(type(r) is str and r and type(n) is int and n>0 for r,n in widths.items()) and
                sum(widths.values()) == scheduler.total_num_scheduled_tokens <= self.limits.max_scheduled_tokens,
                "worker request set or scheduled token budget differs")
        require(all(isinstance(w,WorkerRow) and type(w.lane) is int and 0 <= w.lane < self.limits.max_lanes for w in worker_rows.values()) and
                len({w.lane for w in worker_rows.values()}) == len(worker_rows), "worker lanes are missing, duplicate or out of range")
        cached = scheduler.scheduled_cached_reqs
        fresh = {r.req_id:r for r in scheduler.scheduled_new_reqs}
        old = {r:i for i,r in enumerate(cached.req_ids)}
        require(len(fresh) == len(scheduler.scheduled_new_reqs) and len(old) == len(cached.req_ids) and not fresh.keys() & old.keys()
                and fresh.keys() | old.keys() == widths.keys() and not cached.resumed_req_ids and not cached.new_token_ids and
                cached.all_token_ids.keys() <= old.keys() and len(cached.new_block_ids) == len(cached.num_computed_tokens)
                == len(cached.num_output_tokens) == len(old), "vLLM request topology or cached data disagrees")
        require(all(type(r) is str and r for r in scheduler.finished_req_ids), "invalid retired request")
        active = {r:s for r,s in self._active.items() if r not in scheduler.finished_req_ids}
        retired = tuple(sorted((r,s.generation) for r,s in self._active.items() if r in scheduler.finished_req_ids))
        occupied = {block:r for r,s in active.items() for block in s.blocks}
        lanes, added, generation, cursor = [], set(), self._generation, 0
        for request, row in sorted(worker_rows.items(),key=lambda item:item[1].lane):
            if request in fresh:
                r = fresh[request]
                require(isinstance(r,new_type) and request not in active and r.num_computed_tokens == 0 and
                        r.prompt_token_ids and not any((r.mm_features,r.lora_request,r.pooling_params,r.prompt_embeds is not None,
                        r.prompt_is_token_ids,r.prefill_token_ids is not None and r.prefill_token_ids != r.prompt_token_ids)),
                        "unsupported fresh request or cached prefix")
                check_sampling(r.sampling_params)
                generation += 1
                state = _State(generation,self._tokens(r.prompt_token_ids),(),())
                require(len(state.prompt) <= self.limits.max_positions,"prompt exceeds device context")
                delta = self._blocks(r.block_ids)
            else:
                i = old[request]
                require(request in active,"cached request lacks a live worker owner")
                state = active[request]
                require(cached.num_computed_tokens[i] == len(state.history) and
                        cached.num_output_tokens[i] == state.sampled_count,"cached committed prefix or outputs differ")
                delta = self._blocks(cached.new_block_ids[i])
            past, width, tokens = len(state.history),widths[request],self._tokens(row.tokens)
            stop = past + width
            require(type(row.computed) is int and row.computed == past and
                    stop <= len(tokens) <= self.limits.max_positions and tokens[:past] == state.history,
                    "worker committed prefix or scheduled token extent differs")
            if request in cached.all_token_ids:
                require(self._tokens(cached.all_token_ids[request]) == tokens,"cached reschedule token history differs from worker view")
            if past < len(state.prompt):
                require(stop <= len(state.prompt) and tokens == state.prompt,"worker prompt differs or mixes uncommitted decode")
            else:
                require(width == 1 and len(tokens) == stop and state.pending_token is not None and tokens[past] == state.pending_token,
                        "decode token was not committed by the previous runner result")
            blocks = state.blocks + delta
            block_sz = self.limits.block_positions
            require(row.blocks == blocks and len(blocks) == (stop+block_sz-1)//block_sz and
                    len(set(blocks)) == len(blocks) and not occupied.keys() & set(delta), "worker pages differ, overlap or exceed the scheduled range")
            occupied.update((block,request) for block in delta)
            added.update(delta)
            pages = tuple(Page(block,i*block_sz,min((i+1)*block_sz,self.limits.max_positions)) for i,block in enumerate(blocks))
            slots = tuple(blocks[pos//block_sz]*block_sz+pos%block_sz for pos in range(past,stop))
            lanes.append(Lane(request,state.generation,row.lane,cursor,past,tokens[past:stop],pages,delta,slots,stop>=len(state.prompt)))
            active[request] = replace(state,history=tokens[:stop],blocks=blocks,pending_token=None)
            cursor += width
        zeros = tuple(scheduler.new_block_ids_to_zero or ())
        require(len(active) <= self.limits.max_lanes, "resident request limit exceeded")
        require(len(set(zeros)) == len(zeros) and all(type(block) is int and block in added for block in zeros),
                "scheduler requests zeroing a retained or unowned block")
        binding = Batch(tuple(lanes),retired,zeros)
        self._pending = binding,active,generation
        return binding

    def commit(self, batch, observed_tokens):
        """Advance after the caller has completed execution and verified the result."""
        require(self._pending is not None and batch is self._pending[0], "unowned or stale binding")
        _, staged, generation = self._pending
        expected = {lane.request_id for lane in batch.lanes if lane.needs_sampling}
        require(observed_tokens.keys() == expected,"one actual greedy result per sampling lane is needed")
        committed = dict(staged)
        for request,token in observed_tokens.items():
            self._tokens((token,))
            state = committed[request]
            committed[request] = replace(state,sampled_count=state.sampled_count+1,pending_token=token)
        self._active,self._generation,self._pending = committed,generation,None

    def discard_unsubmitted(self, batch):
        """Cancel before any backend copy, zero or launch has been performed."""
        require(self._pending is not None and batch is self._pending[0], "unowned or stale binding")
        self._pending = None
