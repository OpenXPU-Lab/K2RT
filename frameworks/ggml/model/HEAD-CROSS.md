# Terminal Q6_K contrast

Use two completed clean short graph archives, ALL followed by LAST.
The external owner must establish common model, input, binary, linked
libraries, hardware and prefill history. Compare application records only
after their own exit and hash checks. No device backend is loaded here.

```sh
bash frameworks/ggml/model/build-head-cross.sh "$GGML_INCLUDE" "$PORTABLE_LIBS" "$NEW_DIR"
python3 -IB frameworks/ggml/model/tests/test_head_cross.py
```

Use `frameworks.ggml.model.head_cross`. For each graph collect
`terminal(out, hidden, scores, program=..., report_sha256=...,
hidden_sha256=..., scores_sha256=...)` from the three archive files
and the owner's trusted hashes. The two results are A and B. This scans
the complete archives, verifies replay and extracts only the final wave.
The run descriptor handed to `command(A,B,model_fp,model_sha256=mh)`
must be the original, fully verified read-only GGUF. The owner receives
the executable arguments and stdin bytes. It resolves the two-build
binary and checks the two loaded GGML library identities.

Pass the open descriptor with the same number, all stdin bytes and EOF.
Keep the descriptor and original stamps stable until completion. Refuse
a failed exit, extra output or incomplete stream. Call
`review(A,B,raw,runner_sha256=elf_hash,raw_sha256=output_hash)` on
the binary stdout and trusted inventory. Keep the returned identity,
input and score digests private. Each row is one contiguous little-endian
float32 vocabulary. The order is fixed.

| Row | Last hidden | Width | Check |
|---:|---|---:|---|
| 0 | ALL | last wave m | original ALL last score |
| 1 | ALL | 1 | width change only from row 0 |
| 2 | LAST | m | only the last input vector differs from row 0 |
| 3 | LAST | 1 | original LAST score |

The application uses the same `stack_model::Head`, CPU worker count,
and raw GGUF Q6_K weights as the short graph. It checks that replacing the
last vector leaves all earlier rows in the same batch unchanged. The
verifier rejects any archived diagonal mismatch. Compare rows 0/1 and
2/3 for width at fixed input, and 0/2 and 1/3 for input at fixed width.
A one-row final wave cannot separate the factors. The result only tests
the CPU output operation. Determining the earliest change upstream
requires intermediate evidence. No rates or new hardware approvals follow.
