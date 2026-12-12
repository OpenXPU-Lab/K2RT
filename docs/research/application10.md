# Packed matrix validation with application inputs

Four isolated windows on one K200 recorded 29 successful cases and 110 issued accelerator tasks, split 57 on PD0 and 53 on PD1. Each case ran on one domain. The controller hashed the final output file inside the window and matched it to a precomputed reference. The application runner also reported ten intermediate layer hashes across the four chain runs. The standalone matrix cases ran four graph replays, checked the final readback and reported zero H2D, D2H and copy bytes inside the timed replay interval. Allocation, upload and readback sit outside that interval. [Published counts and hashes](applications10.json)

## Integer application chains

| Application | Inputs and completed work | Checked result |
| --- | --- | --- |
| Optdigits | Eight examples from the official test split. Two device projections per run, with signed rounding and saturation on the host between them. | All 80 INT32 class scores matched on each PD. Six of eight selected predictions matched the labels. The archived CPU result over the full held-out split was 1,623 of 1,797. |
| TensorFlow Lite Micro Hello World INT8 | Eight signed input codes, including −128 and 127. Three device dot products per run. The host adds bias with the folded input zero point, performs Q31 requantization and applies the original ReLU and saturation. | All 264 INT8 values from the three layers matched the selected inputs in the archived TFLite reference on each PD. |

The pipeline feeds each layer with the postprocessed output of its predecessor. Individual layer tests also covered the archived projection inputs and included signed −128 at the activation boundary. [Optdigits fixture](../../examples/digits/README.md) · [UCI dataset](https://doi.org/10.24432/C50P49) · [TFLM fixture and provenance](../../examples/third_party/README.md)

## Q8 projection scale comparison

The MiniCPM cases use the first 128 input and first 128 output channels of `blk.0.attn_q.weight` with captured CPU activations. Error compares the quantized projection with an FP64 sum over the original Q8_0 weights and captured FP32 activations for that same slice. The device matched the ordered quantized FP32 reference on each PD. [Projection errors and output hashes](applications10.json)

| Activation sample | Scale plane | A scale | Saturated codes | Relative output L2 error |
| --- | --- | ---: | ---: | ---: |
| Same decode input | FP16 | 1 | 0 | 25.23% |
| Same decode input | FP32 | 1/32 | 0 | 1.21% |
| Same decode input | FP32 | 1/64 | 1 | 18.55% |
| Two selected prefill inputs | FP32 | 1/64 | 0 | 0.59% |

FP32 scale storage admitted the finer fold for these Q8 weights. Reusing the finer activation scale for an outlying decode input clipped one code and increased error. The published data also includes the distinct Q4 weight requantization cases. These are partial projection measurements with no model-level quality or throughput result. [Packed scale and numerical contract](../../tensor/kl1_flow9/README.md)

## Offline replay

From the source root, run `python3 -B tools/replay_applications10.py --self-test`. It reconstructs both public chains and their five ordered matrix references, checks the recorded hashes and task counts, and recalculates the projection error ratios from aggregate sums. The CPU replay also reconstructs the archived TFLite reference across all 256 input codes. Supply the official Optdigits archive through `--optdigits-archive` to recheck the full held-out CPU result. The optional `--private-fixtures` argument checks independently supplied private references. The distribution leaves out captured activations, private model tensors and references, device outputs, raw device logs and device images. The published device hashes come from the controller's readbacks inside the windows. [Replay tool](../../tools/replay_applications10.py) · [Packed device harness](../../examples/packed/bench.py)
