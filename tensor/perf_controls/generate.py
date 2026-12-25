"""Apply control changes to the byte-pinned v0.4 projection implementation."""
from hashlib import sha256
from pathlib import Path
import sys


BASE = "92d3b62de447285c35390559efd226cfb53f4e9f61e76475da464c6526ac6cc4"


def generate(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != BASE:
        raise ValueError("frozen v0.4 projection source mismatch")
    source = raw.decode("ascii")

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"ambiguous control edit {old!r}")
        source = source.replace(old, new)

    replace("worker_count = 64", "worker_count = 4 * PERF_CORES")
    replace("cluster >= 4 || core >= 16", "cluster >= 4 || core >= PERF_CORES")
    replace("cluster * 16 + core", "cluster * PERF_CORES + core")
    replace("    _x256_vvadd_ls(sum, product, dst);", """    _x256_vvadd_ls(sum, product, dst);
#if PERF_DUP
    _x256_svmul_ls(scalar, vector, product);
    _x256_vvadd_ls(sum, product, dst);
#endif""")
    replace("    __local__ __attribute__((aligned(64))) unsigned char w[output_rows][packet];", """#if PERF_DECODED
    __local__ __attribute__((aligned(64))) float w[output_rows][block_cols];
#else
    __local__ __attribute__((aligned(64))) unsigned char w[output_rows][packet];
#endif""")
    replace("        for (unsigned tile = 0; tile < tiles; ++tile) {\n"
            "            GM2LM(weights + (Index(group) * tiles + tile) * sizeof(w), &w[0][0], sizeof(w));",
            """#if PERF_REUSE || PERF_DECODED
        GM2LM(weights + Index(group) * sizeof(w), &w[0][0], sizeof(w));
#endif
        for (unsigned tile = 0; tile < tiles; ++tile) {
#if !PERF_REUSE && !PERF_DECODED
            GM2LM(weights + (Index(group) * tiles + tile) * sizeof(w), &w[0][0], sizeof(w));
#endif""")
    replace("                constexpr unsigned block_bytes = Q8::block_bytes;", """#if !PERF_DECODED
                constexpr unsigned block_bytes = Q8::block_bytes;
#endif""")
    replace("    __local__ __attribute__((aligned(64))) float cached[2048], scales[output_rows], vector[lanes];", """    __local__ __attribute__((aligned(64))) float cached[2048], vector[lanes];
#if !PERF_DECODED
    __local__ __attribute__((aligned(64))) float scales[output_rows];
#endif""")
    replace("    __local__ __attribute__((aligned(64))) float sums[output_rows][token_tile], unpacked[block_cols];", """    __local__ __attribute__((aligned(64))) float sums[output_rows][token_tile];
#if !PERF_DECODED
    __local__ __attribute__((aligned(64))) float unpacked[block_cols];
#endif""")
    replace("                for (unsigned row = 0; row < output_rows; ++row) scales[row] = unpack_scale(w[row] + block * block_bytes);", """#if !PERF_DECODED
                for (unsigned row = 0; row < output_rows; ++row) scales[row] = unpack_scale(w[row] + block * block_bytes);
#endif""")
    replace("                        const unsigned char *values = w[row] + block * block_bytes + 2;\n"
            "                        for (unsigned col = 0; col < block_cols; ++col)\n"
            "                            sum += (scales[row] * static_cast<float>(Q8::quant(values, col))) * part[col];",
            """#if PERF_DECODED
                        for (unsigned col = 0; col < block_cols; ++col)
                            sum += w[row][col] * part[col];
#else
                        const unsigned char *values = w[row] + block * block_bytes + 2;
                        for (unsigned col = 0; col < block_cols; ++col)
                            sum += (scales[row] * static_cast<float>(Q8::quant(values, col))) * part[col];
#endif""")
    replace("                                vector[lane] = scales[row] * static_cast<float>(Q8::quant(w[row] + block * block_bytes + 2, col));",
            """#if PERF_DECODED
                                vector[lane] = w[row][col];
#else
                                vector[lane] = scales[row] * static_cast<float>(Q8::quant(w[row] + block * block_bytes + 2, col));
#endif""")
    replace("                    const unsigned char *data = w[row] + block * block_bytes;\n"
            "                    const float scale = unpack_scale(data);\n"
            "                    for (unsigned col = 0; col < block_cols; ++col)\n"
            "                        unpacked[col] = scale * static_cast<float>(Q8::quant(data + 2, col));",
            """#if PERF_DECODED
                    const float *unpacked = w[row];
#else
                    const unsigned char *data = w[row] + block * block_bytes;
                    const float scale = unpack_scale(data);
                    for (unsigned col = 0; col < block_cols; ++col)
                        unpacked[col] = scale * static_cast<float>(Q8::quant(data + 2, col));
#endif""")
    return source


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(generate(Path(sys.argv[1])), encoding="ascii", newline="\n")
