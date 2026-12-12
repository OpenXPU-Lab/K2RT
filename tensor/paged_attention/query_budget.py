"""Recompute 200K query-tile traffic and two-domain occupancy from old evidence."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.extend((str(ROOT / "runtime/kv_cache"), str(ROOT / "compiler/placement")))
from gguf_plan import align, plan
from placement import Arena, Domain, Layout

PAGE = 256
PITCH = 576
GROUPS = 4
HEADS = 24
PAIRS = HEADS // 2
LAYERS = 16
GOOD_CATALOG = "8e7e84c6dddd30fbf4517170228e3cc12fbf9f5d97663e77d73cc6dc141c0751"


def traffic(prompt: int, prefix: int) -> dict:
    end = prompt + 3
    if not 1 <= prompt or not 0 <= prefix < prompt or end > 200192:
        raise ValueError("unsupported dense causal request")
    rows = end - prefix
    cold_pairs = (end * (end + 1) - prefix * (prefix + 1)) // 2
    old_q8 = cold_pairs * PAIRS * LAYERS * PITCH
    old_six = cold_pairs * GROUPS * LAYERS * PITCH
    decode = range(prompt + 1, end + 1)
    # Up to 128 queries per launch, four adjacent queries per worker task.
    # Each width 128 boundary resets on the live start and is divisible by 4.
    tile_end = (*range(prefix + 4, prompt, 4), prompt)
    tile_kv = sum((*tile_end, *decode)) * PAIRS * LAYERS * PITCH
    tile_maps = sum((n + 16 * PAGE - 1) // (16 * PAGE)
                    for n in (*tile_end, *decode)) * PAIRS * LAYERS * 64
    pages_spilled = sum((n - 1) // PAGE for n in range(prefix + 1, prompt + 1))
    if prompt - prefix == 1 or (prompt - prefix) % 128 == 1:
        # The bridge sends an isolated final prompt row to the legacy entry.
        pages_spilled -= (prompt - 1) // PAGE
    spill_dir = pages_spilled * HEADS * 1024 * LAYERS
    assert spill_dir >= 0
    launches = ((prompt - prefix + 127) // 128 + 3) * LAYERS
    layer_pages = (prompt + 4 + PAGE - 1) // PAGE
    table_upload = 0 if prefix else LAYERS * align(layer_pages * 4, 64)
    output = rows * HEADS * 1024 * LAYERS
    return {
        "prompt": prompt, "reused_prefix": prefix, "content_tokens": 4,
        "computed_positions": rows, "last_position_count": end,
        "causal_pairs_across_heads_layers": cold_pairs * HEADS * LAYERS,
        "algorithmic_floating_point_equivalent_qk_pv": cold_pairs * HEADS * LAYERS * 1024,
        "pair_kv_read": old_q8, "six_head_kv_read": old_six,
        "query_tile_kv_read": tile_kv, "query_tile_map_read": tile_maps,
        "query_tile_request_read": rows * PAIRS * PITCH * LAYERS + launches * 16 * 64,
        "query_tile_internal_spill_reads": spill_dir, "query_tile_internal_spill_writes": spill_dir,
        "query_tile_final_output_writes": output,
        "legacy_w8_launches": ((prompt - prefix + 7) // 8 + 3) * LAYERS,
        "query_tile_launches": launches,
        "h2d": rows * LAYERS * (PAIRS + GROUPS) * PITCH + launches * 64 + table_upload,
        "d2h": output,
    }


def capacity(catalog: dict, archived: dict, prompt: int, reserve: int) -> dict:
    old = archived["placement"]
    capacities = tuple(old["capacity_bytes"])
    required_slots = (prompt + 4 + PAGE - 1) // PAGE * PAGE
    original = plan(catalog, prompt + 4, list(capacities), [0, 0])
    if (old["tokens"] != prompt+4 or catalog["header_sha256"] != GOOD_CATALOG
            or old["catalog_sha256"] != GOOD_CATALOG
            or original["first_layer_on_pd1"] != old["first_layer_on_pd1"]
            or original["storage_bytes"] != old["storage_bytes"]
            or list(original["arena_bytes"]) != old["arena_bytes"]):
        raise ValueError("historical catalog/placement identity")
    fixed_by_kind = [Counter(), Counter()]
    for a in original["assignments"]:
        if a["kind"] != "kv_q8_0":
            fixed_by_kind[a["pd"]][a["kind"]] += align(a["bytes"], 64)
    layer_pages = required_slots // PAGE
    payload = required_slots * GROUPS * 2 * 272
    padding = required_slots * GROUPS * (PITCH - 2 * 272)
    table = align(layer_pages * 4, 64)
    guard = 128
    per_layer = payload + padding + table + guard
    kv_layers = original["kv_layers"]
    cut = original["first_layer_on_pd1"]
    arenas = tuple(Arena(f"kv.layer.{layer}", int(layer >= cut), per_layer)
                   for layer in kv_layers)
    # These are one-time per-domain reusable staging sizes, not per-layer
    # allocations. Weight/GDN data placement is deliberately unchanged.
    request = 64 + 128 * PAIRS * PITCH
    output = 128 * HEADS * 1024
    snapshot = 156894364  # captured host GDN prefix file, contains serialized metadata
    io = request + guard + output + guard
    domains = tuple(Domain(c, sum(f.values()), reserve + io)
                    for c, f in zip(capacities, fixed_by_kind, strict=True))
    layout = Layout(domains, arenas)
    migration = layout.stage({"kv.layer.31": 1}, 16 * 1024 * 1024)
    moved = asdict(migration)
    del moved["replacement"]
    moved["free_after_publication"] = migration.replacement.free
    return {
        "historical_capacity_bytes": capacities, "first_layer_on_pd1": cut,
        "allocated_token_slots": required_slots, "pages_per_layer": layer_pages,
        "storage_bytes": original["storage_bytes"],
        "fixed_aligned_bytes_by_domain": fixed_by_kind,
        "per_layer": {"payload": payload, "row_padding": padding, "page_table": table,
                      "guards": guard, "allocation": per_layer},
        "arena_bytes_by_domain": layout.resident,
        "arena_bytes_total": sum(layout.resident),
        "query_and_output_by_domain": {"request": request, "output": output,
                                       "guards": 2 * guard, "allocated": io},
        "extra_reserve_bytes_by_domain": [reserve, reserve],
        "available_after_modeled_occupancy": layout.free,
        "host_prefix_snapshot_bytes_observed": snapshot,
        "staging_example_layer_31_to_pd1": moved,
        "excluded_from_actual_reservations": [
            "SDK and hardware allocator overhead", "operator and graph workspaces",
            "executable allocations", "retained activations and copies between layers",
            "extra GDN snapshot if stored on device",
        ],
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    catalog_data = a.catalog.read_bytes()
    archive_data = a.archive.read_bytes()
    result = {
        "planning_only": True, "device_executed": False,
        "catalog_file_sha256": sha256(catalog_data).hexdigest(),
        "archived_plan_sha256": sha256(archive_data).hexdigest(),
        "capacity": capacity(json.loads(catalog_data), json.loads(archive_data), 200000, 0),
        "traffic": [traffic(200000, prefix) for prefix in (0, 199936)],
    }
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
