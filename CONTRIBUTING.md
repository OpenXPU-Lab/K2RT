# Contributing to K2RT

Start from `main` and make a focused change on a topic branch. Include an offline test for changed behavior. Run `bash tools/kl1/test_source_kit.sh` and `python3 -IB tools/reproduce_device.py --self-test`. Document any additional build requirements.

For a new kernel, state the supported types, shapes, packing, precision, accumulation, bounds and synchronization. Include an independent reference, a failing control and the target and compiler identities. Reject unsupported execution requests and hold resources until completion is known.

Submit project source, public documentation, tests and distributable fixtures. Keep lab records, credentials, host details, locally collected data and third-party material without redistribution rights outside the repository.

See [architecture](docs/architecture.md), [build and verification](docs/install.md) and [release notes](CHANGELOG.md).

## Public file checks

In a full clone, verify the root commit against the approved release before enabling the upload check.

```sh
git rev-list --max-parents=0 HEAD
git config --local k2rt.publicRoot "$(git rev-list --max-parents=0 HEAD)"
git config --local core.hooksPath .githooks
python3 -IB tools/check_public.py
```

The hook checks outgoing commits. CI repeats the file check. A change to the file list or executable modes requires a review of the staged paths and the corresponding digest in `tools/check_public.py`.
