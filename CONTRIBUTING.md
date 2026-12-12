# Contributing to K2RT

Start from `main` and make a focused change on a topic branch. Include an offline test for the behavior you changed. Run `bash tools/verify_public.sh` and `python3 -IB tools/replay_public.py --self-test`. Document additional system requirements.

Keep model logic in examples and adapters. For a new kernel, state the supported types, shapes, packing, precision, accumulation, bounds and synchronization. Include the independent reference, a failing control and the target and compiler identities. A dispatch must reject unsupported contracts. Preserve resources until completion is known.

Use an isolated device and the site's approved kernel admission and recovery process. Report data movement, waiting, failure states and both absolute and relative times. Remove credentials, host names, device serials, local paths, proprietary artifacts and any third-party material that lacks redistribution rights. Keep private incident records out of public issues.

See [version management](docs/releases.md) and [architecture](docs/architecture.md).
