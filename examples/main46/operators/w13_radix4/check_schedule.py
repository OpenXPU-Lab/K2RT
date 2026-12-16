# SPDX-License-Identifier: Apache-2.0
"""Offline proof of W13-radix4 resource lifetimes and accumulation widths."""
import json

WINDOW = 16


def model(k, n):
    groups = k // 32
    blocks = k // 256
    tiles = n // 32
    per_cluster = tiles // 4
    shapes = [
        ("mac", 0, 256), ("sc", 256, 352), ("mn", 448, 544),
        ("d", 640, 652), ("dm", 664, 676), ("sums", 736, 768),
        ("scaled_dot", 800, 864), ("scaled_min", 864, 896),
        ("factors", 928, 932), ("dot", 960, 1024),
        ("acc", 1024, 1024 + per_cluster*2),
        ("min", 1216, 1248),
    ]
    for left, right in zip(shapes, shapes[1:]):
        assert left[1] < left[2] <= right[1] < right[2], (left, right)
    small = (7*128*256*63, 3*128*256*63, 128*256*63)
    assert max(small) < 2**24 and 4*small[0] < 2**26
    prior_acc = {}
    seen = set()
    for base in range(0, groups, WINDOW):
        final = base+WINDOW == groups
        state = {}
        for step in range(per_cluster+5):
            touches = []
            outputs = {}
            for delay, src, dst, slots in (
                (0, (), ("weight_l2", "meta_l2"), 2),
                (1, ("weight_l2",), ("weight_l1",), 2),
                (1, ("meta_l2",), ("meta_l1",), 3),
                (2, ("weight_l1",), ("p_l1",), 2),
                (3, ("p_l1", "meta_l1"), ("y_l2",) if final else (), 2),
                (4, ("y_l2",), ("y_rs",), 2),
                (5, ("y_rs",), (), 2),
            ):
                item = step-delay
                if not 0 <= item < per_cluster or (delay >= 4 and not final):
                    continue
                for resource in src:
                    key = (resource, item % (3 if resource == "meta_l1" else 2))
                    assert state[key] == item
                    touches.append(key)
                for resource in dst:
                    key = (resource, item % slots)
                    assert key not in outputs
                    outputs[key] = item
                if delay == 3:
                    if base:
                        assert prior_acc[item] == base-WINDOW
                    prior_acc[item] = base
                if delay == 5:
                    assert item not in seen
                    seen.add(item)
            assert not set(touches) & outputs.keys()
            state.update(outputs)
    assert seen == set(range(per_cluster))
    weight_bytes = k*n
    meta_bytes = 4*n*(groups+blocks)
    q_bytes = (groups//WINDOW)*4*(2*WINDOW*64+1024)
    sums_bytes = (groups//WINDOW)*4*WINDOW*128
    return {"k":k,"n":n,"tiles_per_cluster":per_cluster,
            "max_digit_scaled_moments":small,"l1e_vectors":shapes,
            "dma_bytes":{"weight":weight_bytes,"metadata":meta_bytes,"q":q_bytes,
                         "sums":sums_bytes,"gain":256,"y":n*4}}


if __name__ == "__main__":
    print(json.dumps({"status":"pass","scope":"source-level slots and bounds",
                      "shapes":[model(2048,12288),model(4096,2048)]},indent=2))
