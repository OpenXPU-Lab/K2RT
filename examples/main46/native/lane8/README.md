# Opt-in lane8 for the MAIN46 normal10 GDN30 owner

Apply this directory and examples/main46/operators/q5_lane8 to a
checkout with the published MAIN46 B and normal10 increments. Build
normal10 first. Use its prepared mode directory as the input here.
Keep the intact normal10 library and asset tree for rollback in a new
owner session.

The two selected layers, L8 and L17 on PD0, use CL encoding, two
stock W8 raw-dot launches and CL folding for QKVZ. Their output
projections keep normal10 contracts. In canonical mode the same two
layers also use the canonical recurrence and RMS kernels. All 28
other layers keep their existing graph. Each full GDN row has 302
launches and 30 tail waits. The owner validates 256 descriptors. Both
modes keep their existing sequence, parity, state cache and error
publication rules.

| Mode | GDN image registry | PD0 weight B | PD0 state B | PD0 scratch B |
| --- | ---: | ---: | ---: | ---: |
| lane | 19 | 649023232 | 74680320 | 7740416 |
| canonical | 21 | 649023232 | 74680320 | 7740416 |

PD1 retains capacities 453053184 / 57108480 / 4578816 B. Adding image
roles to the two-domain owner increases its combined binding count by
four or eight. The stock raw-dot image is shared by identity with the
resident IQ4 partial kernel. No extra SDNN role is registered.

## Weight packing and image build

Build the operator images with the operator README's dual-build
procedure. Set OP to that operator source directory. This repository
addition supplies no model or SDK. The source index and base weight
manifest are the inputs from the published B packer. Pack the two extra
front-weight sets into a fresh output directory:

    g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared "$OP/pack.cpp" -o pack_lane8.so
    python3 -B pack_model.py --model MODEL --library pack_lane8.so       --source SOURCE_INDEX --base-manifest BASE_MANIFEST --output LANE_WEIGHTS

The packer verifies each original tensor's extent and digest, ties the
source index to the original packed B manifest, and installs three
planes per layer with a per-file SHA-256 manifest. Keep the resulting
weight directory and the original B and normal10 weight trees available
for the owner lifetime.

## Isolated assembly

    bash build.sh MODE ROOT SO M4 BASE NORMAL_MODE PACKED WIDE LANE_BUILD LANE_WEIGHTS NEW_OUT

MODE is lane or canonical. ROOT, SO, M4, BASE, PACKED and WIDE are the
published normal10 build inputs. NORMAL_MODE is the normal10 product's
mode directory. LANE_BUILD is the operator's dual-build output.
NEW_OUT/mode holds the staged descriptors and images, and NEW_OUT/joint
holds the matching compiled product and runtime assets. The wrapper
checks the original normal10 source tables, the two cold builds and
each loader. It copies native sources into NEW_OUT. No shared owner
or previously built plan is modified.

The source-only staging interface is also available:

    python3 -B generate.py MODE NORMAL_MODE/native/gdn LANE_WEIGHTS/manifest.json NEW_TABLES
    python3 -B prepare.py MODE NORMAL_MODE NEW_MODE --lane-images LANE_BUILD --weights LANE_WEIGHTS

## Local host checks

ABI_TREE is a staged Native17 source tree with include and backends/kl1/v04.
Use the public provider17 stage script to create it if needed.

    bash host_test.sh NORMAL_MODE ABI_TREE
    bash check.sh ABI_TREE NEW_MODE
    bash check_resident.sh ROOT ABI_TREE NORMAL_JOINT_SRC NEW_MODE

host_test.sh generates two isolated host-only modes with synthetic
weight digests. Such a mode has HOST_ONLY and no runtime READY marker.
check.sh exercises both parity tables, each new launch's pointer
roles, unchanged normal10 projections, state reuse boundaries, invalid
counter and failed-launch retirement. It compiles the actual Native17
command planner at O0 and O3 under UBSan. check_resident.sh checks the
whole generated provider source, including owner asset inventory and
expanded physical pool descriptors, without linking or using a device.

The source release does not carry a signed device schedule, remote
controller, captured inputs, machine identity, resident packed data, or
compiled artifacts. Host verification is not device acceptance.
