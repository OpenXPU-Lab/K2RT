# Device source provenance

The CL and SDNN extension sources and the C/C++ host layout, planner and adapter are Apache-2.0 K2RT work. The linked layouts and pin tables come from the IQ2_S MAC17, Fold20/Fold21 and IQ3_XXS staged research lineage. See `LICENSE` for the Apache-2.0 terms.

The quantization formats and the external grid and sign tables follow GGML. The original GGML MIT terms are reproduced in `LICENSE.ggml`. No copies of the embedded grid tables are supplied here. The build consumes the repository KL1 source helper and link-time headers, and the independently provisioned compiler package.
