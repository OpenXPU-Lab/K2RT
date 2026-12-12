"""Run a real model through successive owner-retained Mock KV specializations."""

from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from compiler.v01.graph import require
from compiler.v02 import Compiler, execute_cpu
from compiler.v02.conversation import MockConversation
from runtime.scheduler.chain import DomainBudget, HostLink

from .gguf import sha256_file
from .model import Checkpoint, build_graph
from .replay import write_json


MODEL_SHA = 'c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078'


def frozen_bindings(config, tokens, past, state_names):
    empty = np.empty((past, config.kv_heads, config.head_dim), dtype=np.float32)
    return {'token_ids': np.asarray(tokens, dtype=np.int32),
            'position_ids': np.arange(past, past + len(tokens), dtype=np.int32),
            **dict.fromkeys(state_names, empty)}


def expect_rejected(call):
    try:
        call()
    except (ValueError, MemoryError) as exc:
        return str(exc)
    raise AssertionError('invalid request was dispatched')


def run_model(weights, output, capacity):
    checkpoint = Checkpoint(weights)
    digest = sha256_file(weights)
    require(digest == MODEL_SHA, 'MiniCPM continuation model SHA mismatch')
    cfg = checkpoint.config
    prompt = json.loads(Path(__file__).with_name('minicpm_fixture.json').read_text(encoding='utf-8'))['prompt']
    interface = build_graph(checkpoint)
    states = {f'{kind}{index}': pair[slot] for index, pair in enumerate(interface.cache_outputs)
              for slot, kind in enumerate(('k', 'v'))}
    compiler = Compiler()
    initial = frozen_bindings(cfg, prompt, 0, states)
    initial_plan = compiler.compile(interface.graph, initial)
    cuts = tuple(i for i, command in enumerate(initial_plan.commands, 1) if i < len(initial_plan.commands)
                 and any(value in interface.layer_outputs for value in command.outputs))
    budgets = (DomainBudget(capacity), DomainBudget(capacity))
    link = HostLink(65536, 1_560_000_000, 1_560_000_000)
    conversation = MockConversation(initial_plan, budgets, states, host_link=link, cut_candidates=cuts)
    cpu_state = {}
    lengths = {}
    executions = []
    output.mkdir(exist_ok=False, parents=True)

    def step(request, tokens):
        past = lengths.get(request, 0)
        bindings = frozen_bindings(cfg, tokens, past, states)
        plan = compiler.compile(interface.graph, bindings)
        result = conversation.run(request, plan, bindings)
        reference = execute_cpu(plan, {**bindings, **cpu_state.get(request, {})})
        actual_logits = result.outputs[interface.output]
        expected_logits = reference.outputs[interface.output]
        require(actual_logits.tobytes() == expected_logits.tobytes(), 'Mock logits differ from CPU route')
        cpu_state[request] = {key: reference.outputs[name] for key, name in states.items()}
        actual_state = conversation.state_digests(request)
        for name, array in cpu_state[request].items():
            require(actual_state[name]['sha256'] == sha256(array.tobytes()).hexdigest(),
                    'Mock owner retained different state for ' + name)
        cache, inspection = conversation.inspect_state(request, 'k0', 'v0')
        for name, array in cache.items():
            require(array.tobytes() == cpu_state[request][name].tobytes(), 'diagnostic state differs from CPU')
        new = int(np.argmax(actual_logits[-1]))
        evidence = f'call-{len(executions):02d}-{request}.npz'
        np.savez_compressed(output / evidence, logits=actual_logits, **cache)
        executions.append({
            'request': request, 'past': past, 'inputs': tokens, 'next_token': new,
            'mock': result.metrics, 'cpu': reference.metrics, 'output': evidence,
            'logits_values_exact': int(actual_logits.size), 'all_layer_state': actual_state,
            'diagnostic_d2h_bytes': inspection,
            'without_weight_reuse_h2d_bytes': [a - w + cold for a, w, cold in zip(
                result.metrics['h2d_bytes'], result.metrics['weight_h2d_bytes'],
                conversation.deployment.weights_bytes, strict=True)],
        })
        lengths[request] = past + len(tokens)
        print(f'{request}: past={past} rows={len(tokens)} next={new} '
              f'weight_h2d={result.metrics["weight_h2d_bytes"]}', flush=True)
        return new

    try:
        main_ids = [step('main', prompt)]
        ownership = [dict(domain) for domain in conversation.deployment.weights]
        warm_cut = conversation.deployment.domains
        main_before = conversation.state_digests('main')
        failures = {'old_request_empty_past': expect_rejected(lambda: conversation.run('main', initial_plan, initial))}
        nonempty = frozen_bindings(cfg, [main_ids[-1]], len(prompt), states)
        nonempty_plan = compiler.compile(interface.graph, nonempty)
        failures['new_request_nonempty_past'] = expect_rejected(
            lambda: conversation.run('new', nonempty_plan, nonempty))
        require(conversation.state_digests('main') == main_before, 'invalid request altered committed state')
        side_ids = [step('isolated', prompt[:3])]
        require(conversation.state_digests('main') == main_before, 'new request overwrote main retained state')
        main_ids.append(step('main', [main_ids[-1]]))
        side_ids.append(step('isolated', [side_ids[-1]]))
        main_before_drop = conversation.state_digests('main')
        conversation.drop('isolated')
        require(conversation.state_digests('main') == main_before_drop, 'dropping request changed another cache')
        for _ in range(2):
            main_ids.append(step('main', [main_ids[-1]]))
        require(main_ids == [9691, 1420, 1671, 7993] and side_ids == [35, 416], 'greedy sequence differs from real CPU fixtures')
        require(all(row['mock']['weight_h2d_bytes'] == [0, 0] for row in executions[1:]),
                'packed weights were re-uploaded on a warm specialization')
        require(any(row['mock']['retained_avoided_h2d_bytes'] != [0, 0] for row in executions[1:]),
                'decode did not reuse owner-local retained KV')
        after_release = conversation.release()
    finally:
        conversation.close()

    write_json(output / 'summary.json', {
        'schema': 'k2rt.model.mock-continuation/v02', 'pass': True,
        'weights_sha256': digest, 'budgets_bytes': [capacity] * 2,
        'graph_identity': initial_plan.graph.identity, 'domain_order': warm_cut,
        'owner_identities': conversation.identities, 'owner_constants': ownership,
        'main_prompt': prompt, 'main_greedy': main_ids, 'isolated_greedy': side_ids,
        'rejected_preflight': failures, 'release': after_release, 'calls': executions,
        'modeled_cross_payload': 'CPU host-staged Mock only', 'physical_device_runs': 0,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capacity', type=int, default=1_887_436_800)
    args = parser.parse_args()
    run_model(args.weights, args.output, args.capacity)


if __name__ == '__main__':
    main()
