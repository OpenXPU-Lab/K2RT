# SPDX-License-Identifier: Apache-2.0
"""Run a fixed Torchvision ResNet-50 image-to-logits contract on CPU or K200."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, POINTER, c_char_p, c_float, c_int, c_uint64, c_void_p
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
import torchvision
from torchvision.models import ResNet50_Weights, resnet50


CHECKPOINT = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
MAX_RELATIVE_L2 = 0.015
MAX_ABSOLUTE_ERROR = 0.15
WORK = dict(conv_bn=53, residual_add=16, explicit_relu=16, pools=2, classifier=1)
FUSED_WORK = dict(conv_bn=53, fused_residual=16, pools=2, classifier=1)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(checkpoint):
    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("expected the original Torchvision ImageNet1K V2 checkpoint")
    model = resnet50(weights=None).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model


def weights(model, path):
    def write(stream, tensor):
        stream.write(tensor.detach().numpy().astype("<f4", copy=False).tobytes())

    def folded(stream, conv, norm):
        weight, bias = torch.nn.utils.fusion.fuse_conv_bn_weights(
            conv.weight, conv.bias, norm.running_mean, norm.running_var, norm.eps, norm.weight, norm.bias,
        )
        write(stream, weight)
        write(stream, bias)

    with path.open("xb") as stream:
        stream.write(b"K2RRES50")
        folded(stream, model.conv1, model.bn1)
        for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in layer:
                folded(stream, block.conv1, block.bn1)
                folded(stream, block.conv2, block.bn2)
                folded(stream, block.conv3, block.bn3)
                if block.downsample is not None:
                    folded(stream, block.downsample[0], block.downsample[1])
        write(stream, model.fc.weight)
        write(stream, model.fc.bias)


class Device:
    def __init__(self, library, packed, pd, fuse_residual):
        self.library = lib = CDLL(os.fspath(library.resolve(strict=True)))
        lib.vision_open.argtypes = (c_int, c_char_p, c_int)
        lib.vision_open.restype = c_void_p
        lib.vision_close.argtypes = (c_void_p,)
        lib.vision_close.restype = c_int
        lib.vision_error.argtypes = ()
        lib.vision_error.restype = c_char_p
        lib.vision_run.argtypes = (c_void_p, POINTER(c_float), POINTER(c_float), POINTER(c_uint64))
        lib.vision_run.restype = c_int
        self.handle = lib.vision_open(pd, os.fsencode(packed), fuse_residual)
        if not self.handle:
            self.fail()

    def fail(self):
        raise RuntimeError(self.library.vision_error().decode("ascii", errors="replace"))

    def __call__(self, image):
        incoming = np.asarray(image.contiguous(), dtype=np.float32)
        logits = np.empty(1000, dtype=np.float32)
        stages = (c_uint64 * 3)()
        rc = self.library.vision_run(self.handle, incoming.ctypes.data_as(POINTER(c_float)),
                                     logits.ctypes.data_as(POINTER(c_float)), stages)
        if rc:
            self.fail()
        return logits, dict(zip(("upload_ns", "xdnn_wait_ns", "readback_ns"), stages, strict=True))

    def close(self):
        if self.library.vision_close(self.handle):
            self.fail()


@torch.inference_mode()
def preprocess(raw, transform):
    began = perf_counter_ns()
    with Image.open(BytesIO(raw)) as decoded:
        image = transform(decoded.convert("RGB")).unsqueeze(0)
    return image, began, perf_counter_ns()


def complete(prepared_image, execute):
    image, began, prepared = prepared_image
    computing = perf_counter_ns()
    logits, stages = execute(image)
    evaluated = perf_counter_ns()
    top5 = np.argsort(-logits, kind="stable")[:5].tolist()
    end = perf_counter_ns()
    return logits, dict(latency_ns=end - began, preprocess_ns=prepared - began, ready_wait_ns=computing - prepared,
                        execution_ns=evaluated - computing, rank_ns=end - evaluated, top5=top5, **stages)


def request(raw, transform, execute):
    return complete(preprocess(raw, transform), execute)


def series(photos, transform, execute, loops, overlap):
    sequence = [(repeat, index) for repeat in range(loops) for index in range(len(photos))]
    begin = perf_counter_ns()
    if overlap:
        results = []
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-preprocess") as pool:
            future = pool.submit(preprocess, photos[0], transform)
            for position, (repeat, index) in enumerate(sequence):
                prepared = future.result()
                if position + 1 < len(sequence):
                    future = pool.submit(preprocess, photos[sequence[position + 1][1]], transform)
                results.append((repeat, index, *complete(prepared, execute)))
    else:
        results = [(repeat, index, *request(photos[index], transform, execute)) for repeat, index in sequence]
    return results, perf_counter_ns() - begin


def compare(actual, reference):
    if actual.shape != (1000,) or reference.shape != actual.shape or not np.all(np.isfinite(actual)):
        raise ValueError("invalid image logits")
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    rel = float(np.linalg.norm(delta) / np.linalg.norm(reference.astype(np.float64)))
    absmax = float(np.max(np.abs(delta)))
    if not (rel <= MAX_RELATIVE_L2 and absmax <= MAX_ABSOLUTE_ERROR and actual.argmax() == reference.argmax()):
        raise ValueError(f"logit gate failed: relative_l2={rel}, max_abs={absmax}, top1="
                         f"{actual.argmax()}/{reference.argmax()}")
    return dict(relative_l2=rel, max_absolute=absmax)


@torch.inference_mode()
def run(opts):
    torch.set_num_threads(opts.threads)
    torch.set_num_interop_threads(1)
    output = opts.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_begin = perf_counter_ns()
    model = load(opts.checkpoint)
    model_ns = perf_counter_ns() - model_begin
    categories = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
    photos = [p.read_bytes() for p in opts.image]

    def cpu(image):
        return model(image)[0].numpy(), {}

    reference = [request(photo, transform, cpu)[0] for photo in photos]
    if not all(np.all(np.isfinite(vector)) for vector in reference):
        raise ValueError("CPU produced nonfinite logits")
    stages = dict(model_load_ns=model_ns)
    if opts.library:
        packed = output / "resnet50.fused.bin"
        prepared = perf_counter_ns()
        weights(model, packed)
        stages["weight_export_ns"] = perf_counter_ns() - prepared
        stages["weight_export_sha256"] = digest(packed)
        stages["weight_export_bytes"] = packed.stat().st_size
        began = perf_counter_ns()
        execute = Device(opts.library, packed, opts.pd, opts.fuse_residual)
        stages["device_open_upload_ns"] = perf_counter_ns() - began
    else:
        execute = cpu

    rows = []
    series_ns = {}
    output_hash = sha256()
    try:
        if opts.library:
            packed.unlink()
        for phase, loops in (("warmup", opts.warmups), ("timed", opts.rounds)):
            if opts.series:
                results, series_ns[phase] = series(photos, transform, execute, loops, opts.overlap_preprocess)
            else:
                results = ((repeat, index, *request(photo, transform, execute)) for repeat in range(loops)
                           for index, photo in enumerate(photos))
            for repeat, index, y, row in results:
                checks = compare(y, reference[index])
                blob = np.asarray(y, dtype="<f4").tobytes()
                row.update(phase=phase, repeat=repeat, image=index, logit_sha256=sha256(blob).hexdigest(),
                           label=categories[row["top5"][0]], **checks)
                rows.append(row)
                if phase == "timed":
                    output_hash.update(blob)
                    if repeat == 0:
                        (output / f"image{index}.f32").write_bytes(blob)
                        (output / f"image{index}.ref.f32").write_bytes(reference[index].astype("<f4").tobytes())
    finally:
        if opts.library:
            execute.close()

    samples = [row["latency_ns"] for row in rows if row["phase"] == "timed"]
    result = dict(contract="torchvision-resnet50-imagenet1k-v2/jpeg-to-f32-logits-top5", mode="device" if opts.library else "cpu",
                  pd=opts.pd if opts.library else None, cpu_threads=opts.threads, checkpoint_sha256=CHECKPOINT,
                  library_sha256=digest(opts.library) if opts.library else None,
                  image_sha256=[sha256(photo).hexdigest() for photo in photos],
                  torch=torch.__version__, torchvision=torchvision.__version__, pillow=pillow_version,
                  device_residual="fused" if opts.fuse_residual else "separate" if opts.library else None,
                  device_ops_per_image=(FUSED_WORK if opts.fuse_residual else WORK) if opts.library else {},
                  device_h2d_bytes_per_image=3 * 224 * 224 * 4 if opts.library else 0,
                  device_d2h_bytes_per_image=1000 * 4 if opts.library else 0,
                  numeric_gates=dict(relative_l2=MAX_RELATIVE_L2, max_absolute=MAX_ABSOLUTE_ERROR, top1_equal=True),
                  model_preparation=stages, calls=len(samples), timed_ns=sum(samples), latency_median_ns=median(samples),
                  serial_images_per_s=1e9 * len(samples) / sum(samples), full_timed_logits_sha256=output_hash.hexdigest(),
                  preprocess_in_flight_limit=2 if opts.overlap_preprocess else 1,
                  preprocess_overlap=opts.overlap_preprocess, series_ns=series_ns, rows=rows)
    if opts.series:
        result["series_images_per_s"] = 1e9 * len(samples) / series_ns["timed"]
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("PASS resnet50", result["mode"], len(samples), result["latency_median_ns"], flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--image", action="append", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--library", type=Path)
    cli.add_argument("--fuse-residual", action="store_true")
    cli.add_argument("--series", action="store_true", help="measure one filled and drained ordered series")
    cli.add_argument("--overlap-preprocess", action="store_true", help="prepare one request ahead during execution")
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--warmups", type=int, default=2)
    cli.add_argument("--rounds", type=int, default=8)
    args = cli.parse_args()
    if args.threads < 1 or args.warmups < 1 or args.rounds < 1:
        cli.error("expected positive thread, warmup and round counts")
    if args.fuse_residual and not args.library:
        cli.error("residual fusion requires the K200 library")
    if args.overlap_preprocess and not args.series:
        cli.error("overlap requires series timing")
    if args.series and max(args.warmups, args.rounds) * len(args.image) > 128:
        cli.error("each series is limited to 128 images for bounded output verification")
    run(args)
