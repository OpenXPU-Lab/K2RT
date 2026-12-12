# Pretrained ResNet-50 on K200

This example uses Torchvision ResNet-50 `IMAGENET1K_V2`. The request starts with encoded JPEG bytes already in host memory and ends with 1,000 FP32 logits and five ranked class indices on the host. Each request decodes the JPEG, applies the official resize, crop and normalization, and runs the full network at batch size one. The CPU control uses the original Torchvision inference graph with four inference threads by default.

For a K200 request, the host preprocesses the image, uploads a 602,112-byte tensor and reads back 4,000 bytes of logits before ranking the classes. The device runs 53 convolutions with folded batch normalization, 16 residual additions, 16 explicit residual ReLUs, two pools and the classifier. The stem and early bottleneck activations are fused into convolutions. The C++ client calls the generic XDNN operators with FP32 inputs, weights and outputs and the SDK's INT16 internal convolution and FC mode. K2RT allocates the resident weights and workspace through its native arena against the current physical domain. The logical operator counts describe the application graph. The external device controller records hardware queue deltas independently.

## Prerequisites

Use Linux x86-64, G++, Python 3.11+ with NumPy, Pillow, PyTorch and Torchvision, the K2RT Rust core and the matching XDNN and XRE SDK. The SDK root must contain `xdnn/{include,so}` and `xre/{include,so}`. Use a physical domain that has passed identity, health and exclusive-window admission. Obtain the checkpoint from the [Torchvision ResNet-50 weights](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html) and keep it in a private directory. The exact [checkpoint](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) SHA-256 is `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`.

Two example JPEGs are available from [PyTorch Hub](https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg) and [Torchvision's gallery](https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg). Their SHA-256 digests are `f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a` and `91c383f13fe7baf1c5306def5f50cc5bb0241e64065c081ad57671d33c503891`. The checkpoint and images are supplied by the caller.

## Build and run

Run from the K2RT source root. Use a new output directory for each request series. The build runs the K2RT native arena's host test and checks dynamic linkage before the benchmark.

```sh
bash examples/vision13/build.sh "$SDK" "$RUST_CORE" "$OUT_LIB"
export LD_LIBRARY_PATH="$OUT_LIB:$SDK/xdnn/so:$SDK/xre/so"

python3 -B -m examples.vision13.resnet50 --checkpoint "$WEIGHTS" \
    --image "$DOG1" --image "$DOG2" --output "$OUT_CPU"

python3 -B -m examples.vision13.resnet50 --checkpoint "$WEIGHTS" \
    --image "$DOG1" --image "$DOG2" --output "$OUT_K200" \
    --library "$OUT_LIB/libk2rt_resnet50.so" --pd 0
```

Two warmups and eight timed rounds run per image by default. Each timed row includes JPEG preprocessing, model execution, transfers and waits when applicable, and host ranking. The runner records setup separately and verifies all logits for every image before reporting a pass. The gates require finite outputs, matched top-1, relative L2 at most 0.015 and maximum absolute error at most 0.15 against the independent Torchvision CPU execution. Retain the per-request rows in `metrics.json`, first timed logits and reference tensors, build/linkage receipts and physical queue deltas. The reported serial image rate divides the number of measured requests by the sum of their latencies. It describes this serial workload on the supplied images.

## Recorded comparison

The CPU, PD0, PD0, CPU series used 16 timed images and four warmups per worker. The CPU used PyTorch 2.14.1+cpu and Torchvision 0.29.1+cpu. All workers used the same two JPEGs. The model was resident before the timed requests.

| Worker | Median request (ms) | Serial images/s | PD0 / PD1 task delta |
| --- | ---: | ---: | ---: |
| CPU A | 87.87 | 11.37 | 0 / 0 |
| K200 B | 24.15 | 41.16 | 4,000 / 0 |
| K200 B | 24.07 | 41.17 | 4,000 / 0 |
| CPU A | 90.62 | 11.02 | 0 / 0 |

The serial image rate ratios were 3.62× and 3.73×. In the K200 workers, median JPEG preprocessing took 16.04–16.18 ms and the synchronized XDNN graph took 7.54 ms. Both images retained the same top-five ranking. Across the device workers, the largest full-vector relative L2 was 0.0012632 and the maximum absolute error was 0.003871.

Recompute the timed rates, numerical ranges and physical domain checks from the published sample rows with the standard library. The data includes input and implementation hashes, elapsed times, queue deltas and output digests.

```sh
python3 -B -m examples.vision13.report examples/vision13/recorded-pd0.json
```

Use `--fuse-residual` with the K200 library to select the optional XDNN residual branch. It passes the projected or identity shortcut into the final convolution of each bottleneck and requests fused ReLU on the result. In the separate, fused, fused, separate series on PD1, the fused path improved serial rates by 2.35% and 2.26%. Its synchronized graph median was 6.70 ms versus 7.48 ms and its task count was 168 versus 200 per image, including warmups. Both images retained their CPU top-five ranks. The fused logits differed bitwise from the separate path. Recompute from [the PD1 record](recorded-pd1-fusion.json).

## Overlap JPEG preprocessing with execution

With `--series`, the runner measures a continuous stretch of requests from the first submission to the last ranked output, including fill and drain. Use `--series --overlap-preprocess` to start the next JPEG decode and transform while the current image executes. One host worker with one pending request bounds the staging queue at two images including the image being consumed. XDNN calls and arena ownership stay on the original thread. When a request fails, the host worker drains before the device session closes. The runner retains each series' logits for post-timing verification and caps a series at 128 images.

Run both modes with the same image order, model, device and round counts. Compare `series_images_per_s`, which uses the series wall clock, and `full_timed_logits_sha256`, which hashes every timed FP32 logit vector in request order. Individual request latency can include time waiting after host preprocessing. The sum of those latencies overlaps on the wall clock when preprocessing runs concurrently.

The PD0 series used the separate residual graph in both schedules, with 64 timed images and four warmups per worker. In serial, overlap, overlap, serial order, the measured wall rates were 41.05, 54.72, 56.09 and 40.98 images/s, a 33.32% and 36.87% gain in the two pairs. Every worker issued 13,600 tasks on PD0 and zero on PD1. All 64 timed vectors matched bitwise in request order across the four workers. Median individual request latency rose from 24.00–24.24 ms to 26.53–26.62 ms. Recompute the [overlap record](recorded-pd0-overlap.json) with the same `examples.vision13.report` command.
