# Q4_0 W13 single-row MLP replay

This CPU tool reconstructs the numerical stages of the fixed M1, H3584, I18944 Q4_0 MLP. It uses Python 3.10 or later and NumPy on a little-endian host. The checkout contains no fixture inputs or outputs.

## Prepare inputs

From a GGUF model you can access, use the tensor descriptor to locate each contiguous Q4_0 extent. Export each extent in GGUF storage order with no headers, row padding, dequantization, or repacking. Each 32-element weight block contains one little-endian binary16 scale followed by 16 packed bytes. For block byte `j`, the low nibble is weight index `j` and the high nibble is weight index `j+16`.

| File | Content | K × N | Bytes |
| --- | --- | --- | ---: |
| `g.bin` | Gate weight, for example `blk.0.ffn_gate.weight` | 3584 × 18944 | 38,191,104 |
| `u.bin` | Up weight from the same layer | 3584 × 18944 | 38,191,104 |
| `d.bin` | Down weight from the same layer | 18944 × 3584 | 38,191,104 |
| `x.bin` | One captured little-endian FP32 row immediately before the Gate and Up pair | 3584 × 1 | 14,336 |

The three matrix filenames above are local conventions for this tool. The GGUF tensor type must be Q4_0 and the dimensions and tensor offsets must match the descriptors for your model. If you have verified absolute tensor offsets, you can extract each raw extent using `seek(offset)` followed by `read(38_191_104)`. Capture the actual shared Gate/Up input, including any normalization which precedes it. The replay derives the Down input internally.

Record the four SHA-256 values independently before replay. Supply them in Gate, Up, Down, X order. The first command emits stage hashes, materialized panel hashes, and an independent mathematical SiLU error summary.

```sh
python3 -B tools/mlp37/replay.py --inputs ./local-inputs \
  --input-sha "$G_SHA" "$U_SHA" "$D_SHA" "$X_SHA"
```

## Verify device readbacks

Save the full unguarded bodies from one graph invocation in a directory with these names. Keep the original guard receipts and run identity with the device controller.

| Files | Contents |
| --- | --- |
| `h0.bin`, `h1.bin` | X and residual maxima per 64 values. Each body has 224 active bytes and 32 bytes that retain their initialization. |
| `hq.bin`, `hr.bin`, `hparams.bin` | Two A8 planes with padding, X residual, and parameters. Their sizes are 15,360, 14,336, and 64 bytes. |
| `gp.bin`, `up.bin`, `dp.bin` | Gate, Up, and Down FP32 partials in N32 tile, K32 group, output lane order. Each is 8,486,912 bytes. |
| `g.bin`, `u.bin`, `z.bin` | Gate, Up, and SiLU(Gate) × Up outputs. Each is 75,776 bytes. Keep these files in the readback directory, separate from the raw weight directory. |
| `i0.bin`, `i1.bin` | Complete Z and residual maxima. Each body has 1184 active bytes and 32 bytes that retain their initialization. |
| `iq.bin`, `ir.bin`, `iparams.bin` | Down A8 planes with padding, Z residual, and parameters. Their sizes are 76,800, 75,776, and 64 bytes. |
| `y.bin` | Down result, 14,336 bytes. |

Supply the four 32-bit poison words that the controller used before launch in H0, H1, I0, I1 order. Hexadecimal words require a `0x` prefix.

```sh
python3 -B tools/mlp37/replay.py --inputs ./local-inputs \
  --input-sha "$G_SHA" "$U_SHA" "$D_SHA" "$X_SHA" \
  --objects ./readback-objects --peak-poison "$H0" "$H1" "$I0" "$I1"
```

The replay checks individual FP32 words, including the signs of zeros. A nonzero encoder maximum must have an FP32 magnitude word between `0x02fe0001` and `0x7f7ffffe` inclusive. All-zero inputs use 1 as the fallback maximum. The replay normalizes the original half-scale `0x8000` to positive zero at the multiplication input and preserves finite half subnormals. Each A8 integer dot is scaled independently, combined at FP32 precision, and multiplied by the effective weight scale. Each projection then adds the K32 terms in order from positive zero. HQ and IQ include both 32-byte per-group padding and the 1024-byte zero tail. The four maxima arrays are compared both within their active prefixes and against their independently supplied poison tails.

The SiLU readback must match the FP32 approximation word for word. The report also gives an error diagnostic using a separate FP64 logistic formula, rounded to FP32 first at SiLU and again at multiplication by Up. The Down reference starts from the observed Z so that it can identify errors in Down independently. A Z mismatch still makes the complete replay fail.

The packed-weight entries give whole-buffer SHA-256 values for the expected immutable W and S panels. Compare them with the controller's independently captured W/S hashes. The controller owns validation of guarded read lengths, device identity, allocation addresses, image identity and launch and wait accounting. This CPU tool requires no device, SDK or model service.
