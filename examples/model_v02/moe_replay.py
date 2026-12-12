"""Compile and replay a captured Qwen sparse expert path with CPU IQ kernels."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from compiler.v02 import Builder, Compiler, Tensor, default_registry, execute_cpu
from compiler.v02.kernels import attrs_only
from compiler.v01.graph import require

from .audit import errors
from .gguf import sha256_file
from .replay import write_json


FIXTURE_SHA = '6ea011902e786f5bc4ee3a81d6ae297f977b697cedfc18778ccd5da0bc8af98d'
EXPERTS = (124, 94, 223, 248, 86, 83, 157, 131)
HIDDEN, INTERMEDIATE = 2048, 512
STAGES = {'gate': ('IQ1_S', HIDDEN, INTERMEDIATE), 'up': ('IQ1_S', HIDDEN, INTERMEDIATE),
          'down': ('IQ2_XXS', INTERMEDIATE, HIDDEN)}


def read_capture(path):
    index = (path / 'raw.sha256').read_bytes()
    require(sha256(index).hexdigest() == FIXTURE_SHA, 'unexpected Qwen fixture index')
    pins = {Path(name).name: digest for digest, name in map(str.split, index.decode('ascii').splitlines())}

    def load(name):
        filename = 'code.' + name
        data = (path / filename).read_bytes()
        require(sha256(data).hexdigest() == pins[filename], 'unexpected Qwen capture ' + filename)
        return data

    count = len(EXPERTS)
    weights, targets, inputs = {}, {}, {}
    for stage, (_, incoming, outgoing) in STAGES.items():
        experts = tuple(np.frombuffer(load(stage + '.ids'), dtype='<i4').tolist())
        require(experts == EXPERTS, f'{stage} expert order differs from capture')
        inputs[stage] = np.frombuffer(load(stage + '.input'), dtype='<f4').reshape(count, incoming)
        targets[stage] = np.frombuffer(load(stage + '.output'), dtype='<f4').reshape(count, outgoing)
        weights[stage] = np.frombuffer(load(stage + '.weights'), dtype='u1').reshape(count, outgoing, -1)
    require(np.array_equal(inputs['gate'], inputs['up'])
            and np.all(inputs['gate'] == inputs['gate'][0]), 'captured expert inputs differ across slots')
    routes = np.frombuffer(load('route.output'), dtype='<f4').reshape(1, count)
    require(np.all(np.isfinite(routes)) and np.all(routes >= 0), 'invalid captured route weights')
    target = np.frombuffer(load('sum.output'), dtype='<f4').reshape(1, HIDDEN)
    return inputs['gate'][:1], routes, weights, inputs['down'], targets, target


def registered_kernels(library):
    # The inherited MoE module intentionally supports flat standalone imports.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'runtime/moe'))
    from dispatch import IQ_BYTES
    from iq_native import GroupedIQ, pack

    library = library.resolve(strict=True)
    digest = sha256_file(library)
    engine = GroupedIQ(library)

    def infer_iq(tensors, attrs):
        attrs_only(attrs, 'kind')
        kind = attrs.get('kind')
        require(len(tensors) == 2 and kind in IQ_BYTES, 'expert projection requires a recognized IQ format')
        x, weight = tensors
        require(x.dtype == 'f32' and weight.dtype == 'u8' and len(x.shape) == len(weight.shape) == 2,
                'expert projection requires FP32 rows and packed weight rows')
        count, width = x.shape
        require(0 < count <= 65536 and width > 0 and width % 256 == 0
                and weight.shape[0] > 0 and weight.shape[1] == width // 256 * IQ_BYTES[kind],
                'expert projection shapes and packed extents disagree')
        return Tensor((count, weight.shape[0]))

    def run_iq(args, output, attrs):
        x, weight = args
        packed = [pack(row.tolist()) for row in x]
        for i, row in enumerate(engine.project(attrs['kind'], weight.tobytes(), packed, len(weight), x.shape[1])):
            np.copyto(output[i], np.ctypeslib.as_array(row))

    def infer_sum(tensors, attrs):
        attrs_only(attrs)
        require(len(tensors) > 1 and all(t.dtype == 'f32' and len(t.shape) == 2 for t in tensors),
                'expert reduction requires FP32 weights and expert outputs')
        route, first, *remaining = tensors
        require(route.shape == (first.shape[0], len(tensors) - 1)
                and all(t.shape == first.shape for t in remaining), 'expert route and output extents disagree')
        return first

    def run_sum(args, output, attrs):
        route, *experts = args
        require(np.all(np.isfinite(route)) and np.all(route >= 0), 'invalid selected expert weights')
        output.fill(0)
        scaled = np.empty_like(output)
        for slot, result in enumerate(experts):
            np.multiply(result, route[:, slot, None], out=scaled)
            np.add(output, scaled, out=output)

    registry = default_registry()
    registry.register('iq_expert_linear', infer_iq, run_iq, revision='cpu-iq-group-v1:' + digest)
    registry.register('ordered_expert_sum', infer_sum, run_sum, revision='cpu-ordered-f32/v1')
    return registry, digest


def build_expert_graph(weights):
    builder = Builder()
    activation = builder.input('activation', ('T', HIDDEN))
    route = builder.input('route_weights', ('T', len(EXPERTS)))
    exposed = {name: [] for name in ('gate', 'up', 'swiglu', 'down')}
    for slot, expert in enumerate(EXPERTS):
        tag = f'expert{expert}'

        def project(x, stage):
            kind, _, _ = STAGES[stage]
            weight = builder.constant(f'{tag}.{stage}.weight', weights[stage][slot])
            value = builder.emit('iq_expert_linear', x, weight, name=f'{tag}.{stage}', kind=kind)
            exposed[stage].append(value)
            return value

        gate = project(activation, 'gate')
        up = project(activation, 'up')
        silu = builder.emit('silu', gate, name=f'{tag}.silu')
        mlp = builder.emit('mul', silu, up, name=f'{tag}.swiglu')
        exposed['swiglu'].append(mlp)
        project(mlp, 'down')
    output = builder.emit('ordered_expert_sum', route, *exposed['down'], name='expert_output')
    return builder.finish(output, *(name for names in exposed.values() for name in names)), exposed


def replay(args):
    x, routes, weights, intermediate, targets, total = read_capture(args.fixture)
    registry, library_digest = registered_kernels(args.library)
    graph, exposed = build_expert_graph(weights)
    compiler = Compiler(registry)
    args.out.mkdir(exist_ok=False, parents=False)
    expected = dict(targets, swiglu=intermediate, final=total)
    cases = []
    for count in (1, 7):
        bindings = {'activation': np.repeat(x, count, axis=0), 'route_weights': np.repeat(routes, count, axis=0)}
        plan = compiler.compile(graph, bindings, fuse=True)
        run = execute_cpu(plan, bindings)
        actual = {stage: np.stack([run.outputs[name] for name in names], axis=1)
                  for stage, names in exposed.items()}
        actual['final'] = run.outputs['expert_output']
        compare = {}
        for stage, a in actual.items():
            e = total if stage == 'final' else expected[stage][None]
            e = np.repeat(e, count, axis=0)
            compare[stage] = errors(a, e)
            compare[stage]['different_bits'] = int(np.count_nonzero(a.view(np.uint32) != e.view(np.uint32)))
        np.savez_compressed(args.out / f'rows-{count}.npz', **bindings, **actual)
        write_json(args.out / f'rows-{count}-plan.json', plan.report())
        cases.append({'rows': count, 'input': 'original' if count == 1 else 'seven repeats of original row',
                      'metrics': run.metrics, 'comparison': compare})
    passed = all(all(case['comparison'][stage]['different_bits'] == 0
                     for stage in ('gate', 'up', 'down', 'final'))
                 and case['comparison']['swiglu']['max_abs'] <= 2e-6 for case in cases)
    report = {'schema': 'k2rt.model.moe.capture/v02', 'passed': passed, 'fixture_index_sha256': FIXTURE_SHA,
              'cpu_library_sha256': library_digest, 'expert_ids': list(EXPERTS),
              'projection_formats': {key: value[0] for key, value in STAGES.items()},
              'captured_post_router_scores': routes[0].tolist(), 'router_logits_available': False,
              'cases': cases}
    write_json(args.out / 'run.json', report)
    print(f'Qwen IQ expert graph capture gate: {passed}', flush=True)
    if not passed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('library', type=Path)
    parser.add_argument('out', type=Path)
    replay(parser.parse_args())


if __name__ == '__main__':
    main()
