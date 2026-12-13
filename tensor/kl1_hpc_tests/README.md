# CPU qualification for the experimental KL1 vector paths

From the combined source root run `python -B -m tensor.kl1_hpc_tests`. The suite uses the standard library and generated inputs. No SDK, captures, hardware or remote control are needed. When the experimental sources are an overlay, put that source root and the corresponding K2RT checkout on `PYTHONPATH`.

- `python -B -m unittest tensor.kl1_hpc_tests.test_vector` checks ordered and compact attention state and exact RMS codes.
- `python -B -m unittest tensor.kl1_hpc_tests.test_rms_peak` checks scale intervals, thresholds and per-slice fallback.
- `python -B -m unittest tensor.kl1_hpc_tests.test_attn_dot` prepares all six actual D128 command chains with a CPU-only owner stub and checks destination sizing and alignment. The linked-code proof uses separate device binaries and the hardware runner uses one real owner.
