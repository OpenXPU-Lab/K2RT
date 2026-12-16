# MOE54 ordered graph evidence

This offline replay covers one closed K200 candidate window with the 17-layer
IQ3_S routed MoE, 30-layer GDN, HC and shared experts, ordered QSA, and the
dual-domain Q6_K head. The two requests are the repeated diagnostic prompt
and the ordinary prose prompt. The token inputs contain 60 and 46 tokens,
respectively. Both requests sampled two tokens without prefix-cache reuse.

Run the standard-library verifier with Python 3.10 or later.

    python -B verify.py --negative

The verifier checks the file manifest, queue counter subtraction, global and
per-request operator accounting, real expert grouping and dispatch, M32 binding
order, K52 interval intersections, QSA panel order and waits, and the tokenizer
receipt used for the ordinary completion. The negative controls remove a lazy
bind, corrupt a QSA wait, change a K52 interval result, and alter a Top8 trace.

- The events directory carries only operation evidence. Each K52 ticket uses its
  first enqueue span start as zero. Durations and intersections are preserved.
- The requests directory carries the completion inputs. The tokenizer directory
  carries the ordinary tokenizer request and its token IDs.
- The receipts file carries the projected responses, before and after queue
  counters, expected totals and SHA-256 values of the full controller originals.
  The original queue health, worker exit and restored identities were checked
  during extraction. Those retirement fields are attestations from the extracted
  records; their full private source files are represented by hashes.
- The lib directory contains the offline ledger and routing verification code.

This package supports arithmetic and trace verification of the recorded run.
It carries no device runtime, weights, or remote execution dependencies.
