# Host preparation during same-card peer copies

The resident worker copies 64 KiB between owned HBM allocations in each requested direction. The companion host task checksums an independent 64 KiB buffer. A runs that preparation after the coordinator joins the copy worker. B starts it after dispatch and before joining. Both arms perform the same copies, checksum and guard checks. The comparison measures the elapsed time until both tasks finish. It also measures the copy API interval, host preparation CPU time and the portion of preparation that intersects the API interval. [Fixture](../../runtime/transport/sse13_fixture.py) · [Owner adapter](../../runtime/transport/sse13.py)

Each route has three rotating blocks of nine cases. Each case has two ABBA sequences, with BAAB for PD1 → PD0. Replaying drops the first four rounds. This leaves six measured rounds per arm for each direction and packet count. Duplex starts both source workers, with 64 KiB per direction. All completed rounds require exact independent readback of source, destination and guard bytes on both ends. [Round data](sse13-overlap.json) · [Offline replay](../../tools/replay_sse13.py)

## EDMA

The disabled-direct window completed 27 cases, 216 rounds, 2,016 API copy calls and 1,152 full allocation checks. The compute queues stayed unchanged. The median paired change was positive in both AB and BA for all nine measured shapes. The smallest paired gain was 2.11%, in the BA order for duplex with 16 packets per direction. [Round data](sse13-overlap.json)

| Direction | Packets per direction | A p50 / p95 | B p50 / p95 |
|---|---:|---:|---:|
| PD0 → PD1 | 1 | 195.94 / 204.85 µs | 122.77 / 127.71 µs |
| PD0 → PD1 | 4 | 233.10 / 238.26 µs | 155.19 / 164.47 µs |
| PD0 → PD1 | 16 | 393.85 / 400.16 µs | 316.26 / 318.41 µs |
| PD1 → PD0 | 1 | 194.49 / 201.56 µs | 97.71 / 127.82 µs |
| PD1 → PD0 | 4 | 234.99 / 243.22 µs | 160.38 / 179.00 µs |
| PD1 → PD0 | 16 | 392.00 / 396.77 µs | 314.25 / 321.01 µs |
| Duplex | 1 | 243.41 / 378.23 µs | 238.25 / 266.88 µs |
| Duplex | 4 | 307.55 / 341.71 µs | 207.43 / 314.42 µs |
| Duplex | 16 | 465.42 / 565.98 µs | 461.86 / 485.36 µs |

## Direct SSE

The complete Direct rerun recorded 27 cases, 216 rounds, 2,016 matched kernel acknowledgements and 1,152 full allocation checks. The compute queues stayed unchanged and the Direct switch was restored to disabled. Five of nine shapes had positive median paired changes in both AB and BA. Duplex with four packets had paired changes of −30.03% and −23.27%. Duplex with sixteen packets also had negative paired changes in both orders. [Round data](sse13-overlap.json)

| Direction | Packets per direction | A p50 / p95 | B p50 / p95 |
|---|---:|---:|---:|
| PD0 → PD1 | 1 | 951.04 / 1,106.28 µs | 840.93 / 1,116.10 µs |
| PD0 → PD1 | 4 | 3,662.63 / 4,181.92 µs | 3,587.14 / 3,890.43 µs |
| PD0 → PD1 | 16 | 15,760.51 / 16,121.30 µs | 15,568.68 / 15,884.90 µs |
| PD1 → PD0 | 1 | 719.28 / 1,157.51 µs | 459.89 / 1,041.84 µs |
| PD1 → PD0 | 4 | 3,697.54 / 3,995.16 µs | 3,415.30 / 4,149.86 µs |
| PD1 → PD0 | 16 | 15,606.70 / 15,924.76 µs | 15,359.71 / 16,031.88 µs |
| Duplex | 1 | 822.90 / 1,309.14 µs | 519.64 / 1,016.76 µs |
| Duplex | 4 | 2,973.15 / 4,104.06 µs | 3,775.73 / 4,035.06 µs |
| Duplex | 16 | 15,297.55 / 15,611.93 µs | 15,248.96 / 15,877.83 µs |

## Completion evidence

The stock synchronous Direct route needs an SSE acknowledgement for each accepted copy. The first Direct attempt held its worker when the kernel log snapshots could no longer be joined contiguously. Independent completion and ownership checks retired that worker and restored the disabled setting. The partial timings were excluded. The complete rerun used a read-only `/dev/kmsg` cursor for the exclusive window. The reader requires complete kernel-origin records and rejects an overwritten record, sequence gap, mismatched extent or unexpected acknowledgement. Direct's polling ticks remain per-call driver counters with separate units. [Transport contract](transport.md) · [Linux kernel log ABI](https://www.kernel.org/doc/Documentation/ABI/testing/dev-kmsg)

The native fixture supplies the measurements. The Python adapter offers the same scheduling policy while keeping the transport owner on its caller thread. An application needs independent host work of its own and must preserve the transfer owner's completion and fault-hold contract. The stock driver's sleep policy and the hardware copy protocol were used throughout. [Owner tests](../../runtime/transport/test_sse13.py)

```sh
python3 -IB tools/replay_sse13.py --self-test
python3 -B -m unittest runtime.transport.test_sse13
```
