# SD1.5 full-graph qualification

K2RT ran the 512 × 512 SD1.5 graph with the current Rust runtime, a cold Python process per request and 20 Euler steps. The CPU prepares CLIP conditioning, noise and the schedule. The card executes the U-Net, classifier-free guidance, sampling and VAE. All cases used the same checkpoint, empty negative prompt, positive prompt `a red ceramic mug on a wooden table` and CFG 7.5. The two request seeds were `20261109` and `20261110`. [Build and request contract](../../examples/sd15/replicas/README.md)

| Admission case | Images | Batch to last PNG | Batch to process exit | Images/s to PNG | Issued tasks PD0 / PD1 |
|---|---:|---:|---:|---:|---:|
| Serial on PD0 | 2 | 46.8243 s | 47.1131 s | 0.04271 | 247,920 / 0 |
| Second seed on PD1 | 1 | 23.0532 s | 23.3370 s | 0.04338 | 0 / 123,960 |
| Automatic, one request per PD | 2 | 26.0555 s | 26.3836 s | 0.07676 | 123,960 / 123,960 |

All five completed images matched the independently retained XDNN reference for their seed. That comparison covers four preparation files, all 20 latent checkpoints, the raw VAE output and the PNG per image. The automatic case recorded simultaneous HBM use in 175 samples. Every active domain peaked at 2,683.875 MiB. The single matched qualification pair produced a 1.7971× ratio in batch throughput to the last PNG. Its individual request times were 25.9674 and 26.0548 seconds from launch to PNG. The qualification compares batch placement with two independent requests. [Relative clocks and output digests](sd15-full13.json)

## Reproduction boundary

The qualified replicas profile preserves the historical U-Net and VAE graph structure, weight layouts and staged upload. Its device math uses XDNN convolutions and 512-row HBM attention tiles, with separate QK, softmax, PV and GEGLU operations. K2RT provides physical-domain placement, fenced scratch ownership through its Rust runtime and pointwise Euler execution. The package builder uses the XDNN profile as an explicit option. The separate historical W53 adapter requires image admission for five external SDNN kernels before selecting a device. Its current loader rejects those images pending a reviewed dispatch policy. [Replicas source](../../examples/sd15/replicas/vendor.py) · [Historical image admission](../../examples/sd15/W53-ADMISSION.md)

To rebuild locally, obtain the two pinned W53 and W6 archives under their applicable terms. The importer checks their complete digests and selected source bytes. Supply the compatible XRE and XDNN SDK, checkpoint and tokenizer, and keep their provenance with the installation. The W53/W6 research archives and tokenizer snapshot have no separate redistribution grant in those archives. The reference checkpoint at the pinned upstream revision carries CreativeML OpenRAIL-M. K2RT original code and the vendor components have separate terms. [Archive pins](../../examples/sd15/import_sources.py) · [Pinned checkpoint](https://huggingface.co/Comfy-Org/stable-diffusion-1.5/blob/88ab1c3fe1ac966875589a4539aecafcdd3ede59/v1-5-pruned-emaonly-fp16.safetensors) · [Third-party notices](../../THIRD_PARTY_NOTICES.md)

Use a verified native K2RT installation as `$BASE`, the compatible SDK as `$SDK`, and the two archives in `$ARCHIVES`. Use new `$BUILD` and `$OUTPUT` paths. The installed profile is under `profiles/sd15-replicas/` and its shared library digests must match the native installation. [Profile installer](../../tools/install_frontends.py)

```sh
bash examples/sd15/replicas/build.sh "$SDK" "$BASE" "$ARCHIVES" "$BUILD"
bash examples/sd15/replicas/check_admission.sh "$BUILD"
python3 -B tools/install_frontends.py "$BASE" "$OUTPUT" --sd-replicas "$BUILD/release"
```

For a hardware repetition, the window owner checks loaded library paths, checkpoint and preparation inputs, exclusive hardware locks, the two domains and service health. Start with serial on PD0, then qualify the second seed on PD1 before dispatching the pair. Audit the 26 result files per seed, the sampled U-Net and VAE process mappings, the issue counters and the retirement of both owners. The offline replay recomputes the published timing and digest relationships from the admitted relative-clock data. [Replica source and procedure](../../examples/sd15/replicas/README.md) · [Offline replay](../../tools/replay_sd15_full13.py)

```sh
python3 -B examples/sd15/replicas/test_local.py
python3 -IB tools/replay_sd15_full13.py --self-test
```
