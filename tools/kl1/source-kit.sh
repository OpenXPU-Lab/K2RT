#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# From a reviewed commit, export sources only. No working files or submodules.
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$#" -eq 0 && test ! -t 1 || { echo 'usage: bash tools/kl1/source-kit.sh > NEW.tar.gz' >&2; exit 2; }
commit=$(git rev-parse --verify 'HEAD^{commit}')
paths=(
    LICENSE NOTICE THIRD_PARTY_NOTICES.md Cargo.toml Cargo.lock requirements-host.txt
    README.md README.zh-CN.md docs/architecture.md docs/architecture.zh-CN.md docs/install.md
    CONTRIBUTING.md CHANGELOG.md .gitignore docs/q4-resident.md docs/reproduce-device.md
    docs/research/{hpc-dot,hpc-segments,hpc-scaleall,rows17-three,hpc-m1-grouped}.json
    include runtime native models compiler frameworks tensor quality search backends
    tools/kl1 tools/hpc tools/build_logical_card.py tools/build_platform.py tools/install_frontends.py
    tools/reproduce_device.py tools/admission/allgather64.py
    tests/conformance/logical_fc/{bench.cpp,fixture.hpp}
    tests/conformance/logical_batch/{bench.cpp,negative.cpp,test_verify.py,verify.py}
    ':(exclude)compiler/deep' ':(exclude)compiler/iree_fleet' ':(exclude)compiler/iree_platform'
    ':(exclude)compiler/opencl_fleet' ':(exclude)compiler/v02' ':(exclude)compiler/v03'
)
git -c tar.umask=0022 archive --format=tar --prefix=K2RT/ "$commit" -- "${paths[@]}" | gzip -n -9
