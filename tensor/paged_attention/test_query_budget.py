from argparse import ArgumentParser
import json
from pathlib import Path

from query_budget import Arena, Domain, Layout, capacity, traffic


def expect_reject(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"expected rejection: {message}")


def test_layout():
    spaces = (Domain(1024, 128, 128), Domain(1024, 128, 128))
    arenas = (Arena("a", 0, 512), Arena("b", 1, 512))
    layout = Layout(spaces, arenas)
    assert layout.resident == (512, 512) and layout.free == (256, 256)
    # Releasing outgoing allocations would make this simultaneous swap appear
    # to fit. Each source must stay live while target writes are outstanding.
    expect_reject(lambda: layout.stage({"a": 1, "b": 0}, 128), "migration peak")
    expect_reject(lambda: layout.stage({"a": 0}, 128), "different domain")
    expect_reject(lambda: layout.stage({"other": 1}, 128), "unknown")
    expect_reject(lambda: layout.stage({"a": 2}, 128), "unknown HBM")
    expect_reject(lambda: layout.stage({"a": 1}, 127), "unaligned")
    expect_reject(lambda: Layout(spaces, arenas + arenas), "duplicate")
    expect_reject(lambda: Layout(spaces, (Arena("full", 1, 832),)), "local capacity")
    expect_reject(lambda: Domain(1024, 512, 576), "local capacity")
    assert layout.free == (256, 256)
    small = Layout(spaces, (Arena("x", 0, 256), Arena("y", 1, 512)))
    move = small.stage({"x": 1}, 192)
    assert move.free_while_staged == (512, 0)
    assert move.replacement.free == (768, 0)
    assert move.transient_hbm_bytes == (0, 256)
    assert move.device_to_host_bytes == move.host_to_device_bytes == 256
    assert move.chunks == 2 and move.host_staging_bytes == 192
    assert small.free == (512, 256)


def test_traffic():
    for prompt, prefix in [(1, 0), (257, 128), (131, 2), (256, 0), (200000, 199936)]:
        result = traffic(prompt, prefix)
        launches = []
        for start in range(prefix, prompt, 128):
            launches.append(list(range(start+1, min(start+128, prompt)+1)))
        launches.extend([[n] for n in range(prompt+1, prompt+4)])
        tiles = [n[i:i+4] for n in launches for i in range(0, len(n), 4)]
        spilled = [q for n in launches if len(n)>1 for q in n]
        assert result["query_tile_launches"] == len(launches)*16
        assert result["query_tile_kv_read"] == sum(max(t) for t in tiles)*12*16*576
        assert result["query_tile_map_read"] == sum(1+(max(t)-1)//4096 for t in tiles)*12*16*64
        assert result["query_tile_internal_spill_reads"] == sum((q-1)//256 for q in spilled)*24*16*1024
        assert result["query_tile_internal_spill_reads"] == result["query_tile_internal_spill_writes"]
        assert result["causal_pairs_across_heads_layers"] == sum(map(sum, launches))*384


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("catalog", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    test_layout()
    test_traffic()
    catalog = json.loads(args.catalog.read_bytes())
    archived = json.loads(args.archive.read_bytes())
    result = capacity(catalog, archived, 200000, 0)
    assert result["arena_bytes_total"] == 7379930112
    assert result["available_after_modeled_occupancy"] == (1691927744, 1691907264)
    assert result["staging_example_layer_31_to_pd1"]["chunks"] == 28
    # Single-GiB external reservation fits even during this modeled migration
    # but 1.25 GiB does not. Report them as planner cases, never allocations.
    assert min(capacity(catalog, archived, 200000, 1<<30)[
        "staging_example_layer_31_to_pd1"]["free_while_staged"]) > 0
    expect_reject(lambda: capacity(catalog, archived, 200000, 5<<28), "migration peak")
    print("PASS 2-domain static/peak accounting, causal query-tile traffic, historical Bonsai 200K catalog")
