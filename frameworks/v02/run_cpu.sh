#!/usr/bin/env bash
set -euo pipefail
test -z "$(ls -A /sys)"
test -z "$(find /dev -maxdepth 1 -iname '*xpu*' -o -iname '*nvidia*')"
sha256sum /ortw/onnxruntime-*.whl /ortw/onnx-*.whl /npw/numpy-*.whl
python3 -m pip --disable-pip-version-check install --no-index --no-deps --target /tmp/deps \
  /ortw/onnxruntime-*.whl /ortw/onnx-*.whl /ortw/packaging-*.whl /ortw/flatbuffers-*.whl \
  /ortw/ml_dtypes-*.whl /ortw/protobuf-*.whl /ortw/typing_extensions-*.whl /npw/numpy-*.whl
PYTHONPATH=/torch:/tmp/deps python3 -B /src/frameworks/v02/check_minicpm.py \
  "${K2RT_MINICPM_FIXTURE:?set K2RT_MINICPM_FIXTURE}" /out | tee /out/minicpm.json
