#!/usr/bin/env bash
set -euo pipefail
bash /work/src/tensor/kl1_vector9/build_mock.sh
python3 -IB /work/machine/vector9_triplet_test.py /tmp/vector9-coflow-mock
