# KL1 CL kernel code size

The K200 KL1 CL submission path reports a size fault above 16,384 bytes
after rounding the length up to a 64-byte boundary. The exact upper
boundary was checked offline. A payload within the limit still needs
instruction, resource and numerical checks. The limit
is applied to the executable `KERNEL` bytes, separate from the image's ELF
metadata and the kernel's local-memory usage.

A guarded KL1 CL launch returned XRE 802 with SSE status `0x400000000`.
The raw code was 18,740 bytes and the submitted length was 18,752 bytes.
The status register had only bit 34 set, indicating a code-size exception
on task queue 2. The device snapshot contained no CL task error record.

The KL1 4.33.0 driver source identifies the write to the task queue's
code-size register and the per-queue error mapping. In `src/kl1/xpu_sse.c`,
`xpuhw_sse_enqueue_task_locked` rounds the length up to 64 bytes before
writing `KSIZE`. In the same file, `xpu_sse_print_errmsg` maps bits 32–39
to the 16 KiB limit on queues 0–7. The source file checked for this note
has SHA-256 `cb421f9c56230ac00771289946ea9324d7f7da72edf8d046459cd00dd5a2e47c`.

KL1 CL image proof calls `admit_linked(..., engine="cl")`, which verifies
the aligned size before reading the instruction listing. The SDNN static
proof continues to apply its own engine-specific contract. At runtime the
native provider conservatively applies the same aligned-size ceiling to both
CL and SDNN bindings before registering either image. The SDNN ceiling is
a provider policy, with the physical limit established here for CL only.
The host regression covers both sides of the CL boundary with synthetic
linked ELF images. [Static admission](../../tensor/kl1_isa8/admission.py) · [Boundary regression](../../tensor/kl1_isa8/test_admission.py) · [Native provider](../../backends/kl1/v04/provider.c)
