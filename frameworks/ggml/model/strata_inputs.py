# SPDX-License-Identifier: Apache-2.0
"""Inspection of a pair retained by the caller. No loader or provider dispatch."""
from contextlib import ExitStack
import os
from pathlib import Path
import re

from compiler.gguf import index
from compiler.gguf.index import check, integer


def _roles(model, ple):
    """Identify the fused tensor contract. No claim of full loader compatibility."""
    tensors = index.checked_set([model, ple])
    fields = model.fields
    check(fields.get('general.architecture') == 'qwen4exp', 'architecture')
    check(len(ple.tensors) == 1, 'PLE directory')

    def dim(name):
        v = fields.get('qwen4exp.' + name)
        check(integer(v), name)
        return v

    def tensor(name, shape, kind=None, shard=0):
        owner, t = tensors.get(name + '.weight', (None, None))
        check(owner == shard and t.dims == shape and (not kind or t.dtype == kind), name)
        return t.dtype

    blocks = dim('block_count')
    tail = fields.get('qwen4exp.nextn_predict_layers', 0)
    check(integer(tail, 0, blocks-1) and blocks <= len(model.tensors), 'prediction tail')
    width, ff = dim('embedding_length'), dim('expert_feed_forward_length')
    experts, active = dim('expert_count'), dim('expert_used_count')
    check(active <= experts, 'expert selection')
    step, inner = dim('ssm.time_step_rank'), dim('ssm.inner_size')
    k = dim('ssm.group_count') * dim('ssm.state_size')
    q = dim('attention.indexer.head_count') * dim('attention.indexer.key_length')
    check(len(ple.tensors[0].dims) == 2, 'PLE rank')
    tensor('per_layer_token_embd', (dim('embedding_length_per_layer_input'),
                                    ple.tensors[0].dims[1]), 'BF16', 1)
    head = tensors.get('output.weight', (None, None))[1]
    check(head is not None and len(head.dims) == 2, 'head rank')
    vocab = head.dims[1]
    tensor('output', (width, vocab), 'Q6_K')
    tensor('token_embd', (width, vocab), 'BF16')
    layers = []
    for i in range(blocks-tail):
        p = f'blk.{i}.'
        gdn = p+'attn_qkv_gate.weight' in tensors
        check(gdn != (p+'indexer.q_proj.weight' in tensors), 'ambiguous layer')
        check(p+'nextn.eh_proj.weight' not in tensors, 'trunk contains prediction marker')
        if gdn:
            for name in ('attn_qkv', 'attn_gate', 'ssm_beta', 'ssm_alpha'):
                check(p+name+'.weight' not in tensors, 'split and fused projections')
            tensor(p+'attn_qkv_gate', (width, 2*k+2*inner))
            tensor(p+'ssm_beta_alpha', (width, 2*step), 'BF16')
            tensor(p+'ssm_out', (inner, width))
        else:
            tensor(p+'indexer.q_proj', (width, q))
            tensor(p+'indexer.k_proj', (width, dim('attention.indexer.key_length')))
        formats = {name: tensor(p+'ffn_'+name+'_exps', (*dims, experts))
                   for name, dims in [('gate', (width, ff)), ('up', (width, ff)),
                                      ('down', (ff, width))]}
        layers.append(dict(layer=i, role='gdn' if gdn else 'qsa', experts=formats))
    mtp = list(range(blocks-tail, blocks))
    for i in mtp:
        tensor(f'blk.{i}.nextn.eh_proj', (2*width, width))
    return dict(architecture='qwen4exp', width=width, vocab=vocab, expert_count=experts,
                expert_used_count=active, layers=layers, mtp=mtp)


def strata_inputs(verified):
    """Consume the owner's live validate_weight_receipt(..., True) result, not saved JSON."""
    def digest(s):
        return isinstance(s, str) and re.fullmatch('[0-9a-f]{64}', s)

    check(isinstance(verified, dict) and verified.get('full_hash_checked_this_run') is True
          and digest(verified.get('receipt_sha256')), 'fresh owner verification required')
    files = verified.get('files')
    check(isinstance(files, list) and len(files) == 2, 'trunk and PLE required')
    out, headers = [], []
    keys = ('device', 'inode', 'bytes', 'mtime_ns')

    def matches(st, entry):
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) == tuple(entry[k] for k in keys)

    with ExitStack() as stack:
        retained = []
        for role, entry in zip(('model', 'ple'), files, strict=True):
            check(isinstance(entry, dict) and digest(entry.get('sha256')) and
                  isinstance(entry.get('path'), str) and
                  all(type(entry.get(k)) is int for k in keys), 'weight identity')
            path = Path(entry['path'])
            check(path.is_absolute() and path.is_file() and not path.is_symlink() and
                  path.name == entry.get('name') and matches(path.stat(), entry), 'weight path')
            # Token strings require separate length and payload reads. Batch those
            # reads on shared filesystems while retaining the original open file.
            fp = stack.enter_context(path.open('rb', buffering=256 << 10))
            check(matches(os.fstat(fp.fileno()), entry), 'weight changed')
            retained.append((path, fp, entry))
            header = index.parse(fp, declared_size=entry['bytes'], available=entry['bytes'])
            headers.append(header)
            out.append(dict(role=role, header_sha256=header.header_sha256,
                            **{k:entry[k] for k in ('name', 'path', 'sha256', *keys)}))
        result = _roles(*headers)
        for path, fp, entry in retained:
            check(not path.is_symlink() and matches(path.stat(), entry) and
                  matches(os.fstat(fp.fileno()), entry), 'weight changed during parse')
    return dict(receipt_sha256=verified['receipt_sha256'], files=out, **result)
