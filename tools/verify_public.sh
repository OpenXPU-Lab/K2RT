#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

work=$(mktemp -d "${TMPDIR:-/tmp}/k2rt-public.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$work/cargo" LC_ALL=C
unset LD_PRELOAD LD_LIBRARY_PATH

export PIP_NO_INDEX=1 PYTHONNOUSERSITE=1
python3 -IB -c 'import sys, numpy; print(sys.executable, sys.version, "NumPy", numpy.__version__)' || {
    echo 'Prepare the host environment from requirements-host.txt before offline verification.' >&2
    exit 1
}
if [[ $(uname -m) != x86_64 ]] || ! grep -qw f16c /proc/cpuinfo || ! grep -qw avx /proc/cpuinfo; then
    echo 'Full worker verification requires x86-64 with AVX and F16C.' >&2
    exit 1
fi

rustc --version
cargo test --locked --offline
cargo test --locked --offline --all-features
cargo build --release --locked --offline

library="$CARGO_TARGET_DIR/release"
test -f "$library/libk2rt.so"
for name in caller buffer_caller queue_caller card_caller; do
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -Iinclude "runtime/$name.c" \
        -L"$library" -Xlinker -rpath -Xlinker "$library" -lk2rt -o "$work/$name"
    "$work/$name"
done
python3 -IB tools/reproduce_device.py --self-test
printf '%s\n' 'PASS K2RT host tests and dynamically linked public C ABI'

python3 -B -m unittest compiler.v04.test_commands compiler.v04.test_packed_math \
    compiler.v04.test_packed_graph compiler.v04.test_packed_policy \
    tensor.kl1_flow9.test_proof runtime.transport.latency10_test \
    tensor.kl1_isa8.test_admission tensor.kl1_bridge11.test_contract tensor.kl1_reduce11.test_reduce compiler.v04.test_dataflow
python3 -B -m unittest compiler.v04.test_program examples.networks12.test_graph \
    examples.networks12.test_batch_graph tensor.kl1_attention12.test_contract \
    tensor.kl1_rows12.test_contract runtime.transport.test_packet12 examples.paged13.test_paged
python3 -B -m unittest compiler.v04.test_wide.WideLowering compiler.v04.test_auto_card.CardSelection runtime.transport.test_sse13
python3 -B -m examples.paged13.replay --recorded docs/research/paged13.json > "$work/paged13.json"
python3 -B -m tools.reuse13.q4_replay --recorded docs/research/math-reuse13.json > "$work/q4-reuse13.json"
python3 -IB tools/replay_scale13.py --self-test > "$work/scale13.json"
python3 -B -m unittest compiler.v04.test_mac14 compiler.v04.test_mac14_policy \
    compiler.v04.test_mac14_pipe compiler.v04.test_mac14_fold compiler.v04.test_sharded_output \
    compiler.v04.test_stacked examples.reuse13.test_flash14
python3 -B -m unittest compiler.v04.test_block15 examples.reuse13.flash15.test_contract \
    examples.reuse13.flash15.test_residual_contract
python3 -B -m unittest compiler.v04.test_paired_tiles15 compiler.v04.test_paired_graph15
python3 -B -m examples.reuse13.flash15.deep_replay docs/research/deep15.json > "$work/deep15.json"
python3 -IB tools/replay_paired15.py > "$work/paired15.json"
python3 -IB tools/replay_block15.py > "$work/block15.json"
python3 -IB tools/replay_vllm15.py --recorded docs/research/vllm15.json --arena-mib 2688 > "$work/vllm15.json"
python3 -IB tools/replay_vllm15.py --recorded docs/research/vllm15-arena2492.json --arena-mib 2492 > "$work/vllm15-arena2492.json"
python3 -IB tools/replay_vllm15.py --recorded docs/research/vllm15-arena2304-startup.json --arena-mib 2304 > "$work/vllm15-arena2304-startup.json"
python3 -B -m examples.reuse13.flash15.replay docs/research/flash15.json > "$work/flash15.json"
python3 -B -m examples.reuse13.flash15.residual_replay docs/research/flash15-residual.json > "$work/residual15.json"
python3 -IB tools/replay_direct15.py > "$work/direct15.json"
python3 -IB tools/replay_trace15.py > "$work/trace15.json"
bash examples/minicpm/mock.sh "$library"
python3 -B examples/minicpm/check_worker_lifecycle.py "$library/libmock.so"
python3 -IB tools/replay_provider14.py > "$work/provider14.txt"
python3 -IB tools/replay_vllm14.py --recorded docs/research/vllm14.json > "$work/vllm14.json"
python3 -IB tools/replay_flash14.py verify > "$work/flash14.json"
for suite in q414 sd14 sse14; do
    python3 -IB "tools/replay_$suite.py" > "$work/$suite.json"
done
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror examples/sd15/provider_admission_test.cpp -o "$work/admission14"
"$work/admission14"
python3 -IB tools/replay_sd15_full13.py --self-test > "$work/sd15-full13.json"
python3 -IB tools/replay_sse13.py --self-test > "$work/sse13.json"
for evidence in recorded-pd0 recorded-pd1-fusion recorded-pd0-overlap; do
    python3 -IB examples/vision13/report.py "examples/vision13/$evidence.json" > "$work/$evidence.json"
done
python3 -IB tools/bench_reduce11_plan.py --self-test --verify-recorded > "$work/proof-planning.json"
for suite in networks12 latency12 overlap12 residual12 resident10 requests10 applications10 transport10 flow11 sse11; do
    python3 -IB "tools/replay_$suite.py" --self-test > "$work/$suite.json"
    python3 -IB -m json.tool "$work/$suite.json" >/dev/null
done
python3 -IB tools/compare_flow11.py --table
python3 -IB tools/replay_reduce11.py --self-test
python3 -IB tools/replay_fanout11.py --self-test
"${CC:-cc}" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared examples/dataflow/encode.c -lm -o "$work/control.so"
python3 -B -m examples.dataflow.fixtures "$work/fixtures" --bundle mix-small
python3 -B -m examples.dataflow.fixtures "$work/fixtures" --bundle mix-small --verify
printf '%s\n' 'PASS graph, encoding and device measurement replays'

python3 -B -m unittest examples.kl1_v04.test_joint_holdout examples.kl1_v04.test_portfolio_compare
python3 -B -m unittest compiler.test_portfolio compiler.test_dispatch compiler.platform.test_portfolio_routes \
    compiler.v04.test_fast16_portfolio compiler.v04.test_fast16_rect compiler.v04.test_stream16 \
    examples.reuse13.test_stream16_portfolio runtime.transport.test_receipt16
python3 -B -m examples.reuse13.stream16_replay > "$work/stream16.jsonl"
python3 -B -m examples.reuse13.stream16_greedy > "$work/greedy16.json"
python3 -B -m examples.reuse13.stream16_portfolio --budget-bytes 4000000000 2000000000 > "$work/paired-selection.json"
python3 -IB examples/kl1_v04/fast16_review.py --recorded docs/research/fast16-abba.json > "$work/fast16.json"
python3 -IB examples/kl1_v04/fast16_review.py --recorded docs/research/fast16-holdout.json \
    --calibration docs/research/fast16-topology.json > "$work/holdout16.json"
python3 -IB tools/replay_flow16.py --self-test > "$work/flow16.json"
printf '%s\n' 'PASS provider selection, graph scheduling, resident execution and Direct receipts'

python3 -B -m unittest compiler.test_admission compiler.v04.test_row_policy17 compiler.v04.shared17_test \
    examples.reuse13.multi17_test compiler.platform.test_joint17 compiler.platform.test_crossover17
python3 -B -m examples.reuse13.multi17_replay --profile docs/research/rows17-paired.json \
    --profile docs/research/rows17-three.json > "$work/rows17.jsonl"
python3 -IB tools/replay_shared17.py > "$work/shared17.json"
python3 -B compiler/platform/replay_fw17.py --self-test > "$work/fw17.json"
python3 -B compiler/platform/replay_joint17.py --self-test > "$work/fw17-joint.json"
printf '%s\n' 'PASS measured regions, shared residency, full graph and framework evidence'
python3 -B compiler/platform/replay_fw17_rejection.py --self-test > "$work/fw17-rejection.json"
python3 -B -m unittest examples.kl1_v04.test_teardown compiler.platform.test_fw17_locks

python3 -B -m unittest compiler.platform.test_projection20 compiler.v04.test_group20 \
    tensor.kl1_hpc_dense.test_contract tensor.kl1_hpc_dense.test_pack28 \
    tensor.kl1_hpc_dense.test_plan tensor.kl1_hpc_dense.test_scaleadd \
    tensor.kl1_hpc_exact.test_exact tensor.kl1_hpc_exact.test_quad tensor.kl1_hpc_four.test_contract \
    tensor.kl1_hpc_simd.test_lowering tensor.kl1_hpc_tests.test_attn_dot \
    tensor.kl1_hpc_tests.test_resident_lowering tensor.kl1_hpc_tests.test_rms_peak tensor.kl1_hpc_tests.test_vector \
    tools.hpc.test_exact_ledger tools.hpc.test_precision_ledger tools.hpc.test_replay \
    tools.hpc.test_rounds tools.hpc.test_segments
python3 -B -m tools.hpc.replay docs/research/hpc-{dense,exact,four,many,match17,prefill,vector}.json > "$work/hpc-replay.txt"
python3 -B -m tools.hpc.rounds docs/research/hpc-{dot,rmspeak,transfer}.json > "$work/hpc-rounds.txt"
python3 -B -m tools.hpc.precision docs/research/hpc-precision-{grouped,long,native16}.json > "$work/hpc-precision.jsonl"
python3 -B -m tools.hpc.scaleadd docs/research/hpc-{scaleadd,scaleall}.json > "$work/hpc-scaleadd.txt"
python3 -B -m tools.hpc.segments docs/research/hpc-segments.json > "$work/hpc-segments.json"
python3 -B -m tensor.kl1_hpc_m1_grouped.costs docs/research/hpc-m1-grouped.json > "$work/hpc-m1-grouped.txt"
printf '%s\n' 'PASS KL1 math, projection and framework replays'

python3 -B -m unittest compiler.v04.test_graph20 compiler.v04.test_policy20 compiler.v04.test_encode20 \
    compiler.v04.test_panel_gather20 compiler.platform.test_projection_budget20 compiler.platform.test_resident20 \
    compiler.v04.attention20_test
python3 -B -m examples.hpc.attention20_replay docs/research/attention20.json > "$work/attention20.json"
python3 -IB tools/replay_graph20.py > "$work/graph20.json"
printf '%s\n' 'PASS measured graph routes, shared resident projections and paged attention'

python3 -B -m unittest tools.hpc.compact_test compiler.v04.test_policy21 compiler.v04.test_encode21 compiler.platform.test_projection20
python3 -B -m tools.hpc.m1split docs/research/hpc-m1-split.json > "$work/m1split.json"
python3 -B -m tools.hpc.compact docs/research/hpc-compact-ledger.json > "$work/compact.txt"
python3 -B -m compiler.v04.policy21 --verify --evidence docs/research
python3 -IB tools/replay_graph21.py > "$work/graph21.json"
printf '%s\n' 'PASS compact projections, split encoding and resident crossover'

python3 -B -m unittest compiler.platform.test_w8_evidence22 compiler.platform.test_execution_audit22 \
    compiler.platform.test_w8_binding22 compiler.platform.test_mixed22
python3 -B -m compiler.platform.w8_evidence22 docs/research/w8-serve22.json \
    --physical-pd 1 --group single-en --budget-bytes 0 3221225472 > "$work/w8-single22.json"
python3 -B -m compiler.platform.w8_evidence22 docs/research/w8-serve22.json \
    --physical-pd 0 --group ordered-same --budget-bytes 3221225472 0 > "$work/w8-quarantine22.json"
printf '%s\n' 'PASS single-domain W8A16 evidence, mixed planning and owner audit'

python3 -B -m unittest discover -s compiler/lowbit -t .
(cd examples/gguf38 && python3 -B -m unittest test_smoke test_guard)
python3 -IB examples/gguf38/replay.py
python3 -B -m unittest runtime.test_endpoint37 examples.hpc.test_worker37 examples.hpc.test_route37
python3 -IB tools/mlp37/metrics.py docs/research/mlp37.json --sha256 6a5c5114beaa3b3c04a114f5a17f64669e7846756f7831d105315285084fd511
python3 -B -m unittest runtime.test_endpoints36 compiler.platform.test_resident36 compiler.platform.test_native_io36
python3 -B -m unittest backends.kl1.v04.test_stage_mlp35 runtime.test_q4_mlp35 compiler.platform.test_mixed35 tensor.kl1_hpc_mlp32.test_plan tensor.kl1_hpc_mlp32.test_gu34

# MAIN42. Device windows are separate from these host checks.
python3 -IB examples/main41/native/verify_main42.py --repo .
sh examples/main41/native/tests/run_main42.sh
python3 -IB examples/main42/graph/tests/tools.py
python3 -B examples/main42/strata/test_combined42.py
python3 -IB tensor/kl1_dense_m1/check_evidence.py
sh examples/main41/native/tests/run_wsd42.sh
python3 -IB tensor/kl1_dense_m1/w13/verify.py
python3 -IB examples/main42/verify_results.py

# MAIN43 resident experts and aggregate device evidence.
sh examples/main43/native/tests/run.sh
python3 -IB examples/main43/verify.py
