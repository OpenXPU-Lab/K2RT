"""Dense Llama-family GGUF importer and CPU-only decoder for K2RT's graph IR."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

from .gguf import ArrayCount, GGUF, Q8_0


@dataclass(frozen=True)
class Config:
    name: str
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    theta: float
    epsilon: float
    vocab: int
    context: int
    eos: int | None
    end_tokens: tuple[int, ...]
    attention_scale: float

    @classmethod
    def from_gguf(cls, gguf: GGUF) -> Config:
        meta = gguf.metadata
        if meta.get('general.architecture') != 'llama':
            raise ValueError('this frontend supports the llama GGUF architecture')
        if meta.get('llama.expert_count', 0) or meta.get('llama.attention.sliding_window', 0):
            raise ValueError('MoE and sliding-window checkpoint architectures require a separate graph')
        if (meta.get('llama.rope.scaling.type', 'none') not in ('none', 'linear')
                or meta.get('llama.rope.scaling.factor', 1.0) != 1.0):
            raise ValueError('this frontend supports unscaled RoPE')

        def positive(key, default=None):
            value = meta.get('llama.' + key, default)
            if type(value) is not int or value <= 0:
                raise ValueError(f'invalid model configuration: {key}')
            return value

        hidden = positive('embedding_length')
        heads = positive('attention.head_count')
        kv_heads = positive('attention.head_count_kv', heads)
        head_dim = positive('attention.key_length', hidden // heads)
        rotary_dim = positive('rope.dimension_count', head_dim)
        theta = meta.get('llama.rope.freq_base', 10000.0)
        epsilon = meta.get('llama.attention.layer_norm_rms_epsilon')
        scale = meta.get('llama.attention.scale', 0.0) or 1.0 / sqrt(head_dim)
        vocabulary = meta.get('tokenizer.ggml.tokens')
        vocab = positive('vocab_size', vocabulary.count if isinstance(vocabulary, ArrayCount) else None)
        eos = meta.get('tokenizer.ggml.eos_token_id')
        if (heads % kv_heads or rotary_dim % 2 or rotary_dim > head_dim
                or positive('attention.value_length', head_dim) != head_dim):
            raise ValueError('inconsistent attention head dimensions')
        if not all(type(value) in (float, int) and isfinite(value) and value > 0
                   for value in (theta, epsilon, scale)):
            raise ValueError('invalid RoPE, attention scale, or RMSNorm epsilon')
        if eos is not None and (type(eos) is not int or not 0 <= eos < vocab):
            raise ValueError('invalid EOS token')
        if isinstance(vocabulary, ArrayCount) and vocabulary.count != vocab:
            raise ValueError('GGUF vocabulary count disagrees with configured size')
        text_ends = {b'</s>', b'<|end_of_text|>', b'<|endoftext|>', b'<|eot_id|>', b'<|im_end|>', b'<|eom_id|>'}
        stops = set(gguf.matching_token_ids(text_ends))
        for key in ('eos_token_id', 'eot_token_id', 'eom_token_id'):
            token = meta.get('tokenizer.ggml.' + key)
            if token is not None:
                if type(token) is not int or not 0 <= token < vocab:
                    raise ValueError(f'invalid generation stop token for {key}')
                stops.add(token)
        return cls(meta.get('general.name', 'llama'), positive('block_count'), hidden,
                   positive('feed_forward_length'), heads, kv_heads, head_dim, rotary_dim,
                   theta, epsilon, vocab, positive('context_length'), eos, tuple(sorted(stops)), scale)


class Checkpoint:
    def __init__(self, path: Path):
        self.gguf = GGUF(path)
        self.config = Config.from_gguf(self.gguf)
        cfg = self.config
        self.output_name = 'output.weight' if 'output.weight' in self.gguf.tensors else 'token_embd.weight'
        wanted = {
            'token_embd.weight': (cfg.vocab, cfg.hidden),
            self.output_name: (cfg.vocab, cfg.hidden),
            'output_norm.weight': (cfg.hidden,),
        }
        for idx in range(cfg.layers):
            prefix = f'blk.{idx}.'
            projections = {
                'attn_q': (cfg.heads * cfg.head_dim, cfg.hidden),
                'attn_k': (cfg.kv_heads * cfg.head_dim, cfg.hidden),
                'attn_v': (cfg.kv_heads * cfg.head_dim, cfg.hidden),
                'attn_output': (cfg.hidden, cfg.heads * cfg.head_dim),
                'ffn_gate': (cfg.intermediate, cfg.hidden),
                'ffn_up': (cfg.intermediate, cfg.hidden),
                'ffn_down': (cfg.hidden, cfg.intermediate),
            }
            for name, shape in projections.items():
                wanted[prefix + name + '.weight'] = shape
                if prefix + name + '.bias' in self.gguf.tensors:
                    wanted[prefix + name + '.bias'] = shape[:1]
            for name in ('attn_norm', 'ffn_norm'):
                wanted[prefix + name + '.weight'] = (cfg.hidden,)
        for name, shape in wanted.items():
            info = self.gguf.tensors.get(name)
            if info is None or info.shape != shape or (len(shape) == 1 and info.ggml_type == Q8_0):
                raise ValueError(f'missing or incompatible model tensor {name}, expected {shape}')
        unexpected = self.gguf.tensors.keys() - wanted.keys()
        if unexpected:
            raise ValueError(f'unsupported additional model tensors: {sorted(unexpected)}')

    def array(self, name: str) -> np.ndarray:
        values = self.gguf.tensor(name)
        if self.gguf.tensors[name].ggml_type == Q8_0:
            return values
        return values.astype(np.float32, copy=False)


@dataclass(frozen=True)
class GraphInterface:
    graph: object
    cache_outputs: tuple[tuple[str, str], ...]
    layer_outputs: tuple[str, ...]
    output: str


def _add_block(builder, checkpoint: Checkpoint, bind, x, positions, index):
    cfg = checkpoint.config
    label = f'layer{index}'
    prefix = f'blk.{index}.'

    def emit(op, *inputs, name, **attrs):
        return builder.emit(op, *inputs, name=f'{label}.{name}', **attrs)

    def linear(x, key, group=None):
        weight = prefix + key + '.weight'
        bias = prefix + key + '.bias'
        args = [x, bind(weight)]
        if bias in checkpoint.gguf.tensors:
            args.append(bind(bias))
        op = 'linear_q8' if checkpoint.gguf.tensors[weight].ggml_type == Q8_0 else 'linear'
        return emit(op, *args, name=key, **({'group': group} if group is not None else {}))

    k_past = builder.input(f'k{index}', ('P', cfg.kv_heads, cfg.head_dim))
    v_past = builder.input(f'v{index}', ('P', cfg.kv_heads, cfg.head_dim))
    norm = emit('rms_norm', x, bind(prefix + 'attn_norm.weight'), name='attn_norm', eps=cfg.epsilon)
    q, k, v = (linear(norm, name, 'qkv') for name in ('attn_q', 'attn_k', 'attn_v'))
    q = emit('reshape', q, name='q_layout', shape=('T', cfg.heads, cfg.head_dim))
    k = emit('reshape', k, name='k_layout', shape=('T', cfg.kv_heads, cfg.head_dim))
    v = emit('reshape', v, name='v_layout', shape=('T', cfg.kv_heads, cfg.head_dim))
    rotary = {'theta': cfg.theta, 'rotary_dim': cfg.rotary_dim, 'interleaved': True}
    q = emit('rope', q, positions, name='q_rope', **rotary)
    k = emit('rope', k, positions, name='k_rope', **rotary)
    k = emit('cache_append', k_past, k, name='k_cache', axis=0)
    v = emit('cache_append', v_past, v, name='v_cache', axis=0)
    scores = emit('attention_scores', q, k, name='scores', scale=cfg.attention_scale)
    masked = emit('causal_mask', scores, name='masked')
    probability = emit('softmax', masked, name='probability', axis=-1)
    output = emit('attention_values', probability, v, name='attention')
    output = emit('reshape', output, name='attention_layout', shape=('T', cfg.heads * cfg.head_dim))
    after_attn = emit('add', x, linear(output, 'attn_output'), name='attention_residual')
    norm = emit('rms_norm', after_attn, bind(prefix + 'ffn_norm.weight'), name='ffn_norm', eps=cfg.epsilon)
    gate = emit('silu', linear(norm, 'ffn_gate'), name='silu')
    gated = emit('mul', gate, linear(norm, 'ffn_up'), name='swiglu')
    result = emit('add', after_attn, linear(gated, 'ffn_down'), name='output')
    return result, (k, v)


def build_graph(checkpoint: Checkpoint, *, expose_layers=False, block=None) -> GraphInterface:
    """Build a complete decoder or one real Transformer block with explicit K/V state."""
    from compiler.v02 import Builder

    cfg = checkpoint.config
    builder = Builder()
    bound = {}

    def bind(name):
        if name not in bound:
            bound[name] = builder.constant(name, checkpoint.array(name))
        return bound[name]

    positions = builder.input('position_ids', ('T',), dtype='i32')
    if block is None:
        tokens = builder.input('token_ids', ('T',), dtype='i32')
        op = 'embedding_q8' if checkpoint.gguf.tensors['token_embd.weight'].ggml_type == Q8_0 else 'embedding'
        x = builder.emit(op, tokens, bind('token_embd.weight'), name='embedding')
        layer_indices = range(cfg.layers)
    else:
        if not 0 <= block < cfg.layers:
            raise ValueError(f'invalid block number {block}')
        x = builder.input('hidden', ('T', cfg.hidden))
        layer_indices = [block]
    layers = []
    caches = []
    for layer in layer_indices:
        x, kv = _add_block(builder, checkpoint, bind, x, positions, layer)
        layers.append(x)
        caches.append(kv)
    if block is None:
        x = builder.emit('rms_norm', x, bind('output_norm.weight'), name='final_norm', eps=cfg.epsilon)
        op = 'linear_q8' if checkpoint.gguf.tensors[checkpoint.output_name].ggml_type == Q8_0 else 'linear'
        x = builder.emit(op, x, bind(checkpoint.output_name), name='logits')
    outputs = [x, *(name for pair in caches for name in pair)]
    if expose_layers:
        outputs.extend(layer for layer in layers if layer != x)
    return GraphInterface(builder.finish(*outputs), tuple(caches), tuple(layers), x)


@dataclass(frozen=True)
class Step:
    logits: np.ndarray
    layers: tuple[np.ndarray, ...]
    plan: object
    metrics: dict


class Decoder:
    def __init__(self, checkpoint: Checkpoint, *, expose_layers=False, fuse=True, max_context=None):
        from compiler.v02 import Compiler

        self.config = checkpoint.config
        self.capacity = self.config.context if max_context is None else max_context
        if type(self.capacity) is not int or not 1 <= self.capacity <= self.config.context:
            raise ValueError('requested cache capacity exceeds configured context')
        self.graph = build_graph(checkpoint, expose_layers=expose_layers)
        self.compiler = Compiler()
        self.fuse = fuse
        self.expose_layers = expose_layers
        self.reset()

    def reset(self):
        self.length = 0
        empty = np.empty((0, self.config.kv_heads, self.config.head_dim), dtype=np.float32)
        empty.setflags(write=False)
        self.cache = ((empty, empty),) * self.config.layers

    def step(self, token_ids) -> Step:
        from compiler.v02 import execute_cpu

        tokens = np.asarray(token_ids)
        if (tokens.ndim != 1 or tokens.size == 0 or tokens.dtype.kind not in 'iu'
                or np.any(tokens < 0) or np.any(tokens >= self.config.vocab)):
            raise ValueError('expected a nonempty sequence of valid integer token IDs')
        end = self.length + len(tokens)
        if end > self.capacity:
            raise ValueError(f'KV cache would exceed configured capacity {self.capacity}')
        bindings = {
            'token_ids': np.ascontiguousarray(tokens, dtype=np.int32),
            'position_ids': np.arange(self.length, end, dtype=np.int32),
        }
        for index, (key, value) in enumerate(self.cache):
            bindings[f'k{index}'] = key
            bindings[f'v{index}'] = value
        plan = self.compiler.compile(self.graph.graph, bindings, fuse=self.fuse)
        execution = execute_cpu(plan, bindings)
        outputs = execution.outputs
        logits = outputs[self.graph.output]
        layers = tuple(outputs[name] for name in self.graph.layer_outputs) if self.expose_layers else ()
        next_cache = tuple((outputs[k], outputs[v]) for k, v in self.graph.cache_outputs)
        for pair in next_cache:
            for tensor in pair:
                tensor.setflags(write=False)
        self.cache = next_cache
        self.length = end
        return Step(logits, layers, plan, execution.metrics)
