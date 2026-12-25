// SPDX-License-Identifier: MIT
// The scalar-row elementwise kernel shares its RMS reduction with the fused
// RMS-and-vector-multiply operation at widths divisible by the SIMD tile.
static bool single_rms_mul_enabled() {
    const char * value = std::getenv("GGML_KUNLUN_SINGLE_RMS_MUL");
    return value && std::strcmp(value, "1") == 0;
}

static bool single_rms_mul_queue_enabled() {
    const char * value = std::getenv("GGML_KUNLUN_SINGLE_RMS_MUL_QUEUE");
    return value && std::strcmp(value, "1") == 0;
}

static bool single_rms_mul_parallel(int rows, const char * mode) {
    if (mode && std::strcmp(mode, "legacy") == 0) return false;
    return rows <= 16 || (rows <= 32 && mode && std::strcmp(mode, "parallel") == 0);
}

static bool single_rms_mul_f32(const ggml_tensor * tensor, int id) {
    if (!tensor || !tensor->data || tensor->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(tensor) || (uintptr_t)tensor->data % 64 != 0) return false;
    const auto * buffer = buffer_of(tensor);
    return buffer && !buffer->type->split && buffer->type->id == id &&
           ggml_nbytes(tensor) <= UINTPTR_MAX - (uintptr_t)tensor->data;
}

static bool single_rms_mul_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const auto pa = (uintptr_t)a->data;
    const auto pb = (uintptr_t)b->data;
    return pa < pb ? ggml_nbytes(a) <= pb - pa : ggml_nbytes(b) <= pa - pb;
}

static const ggml_tensor * single_rms_mul_weight(const ggml_cgraph * graph, int i, int id, const char * mode,
                                                bool queue_parallel = false) {
    const enum ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL};
    if (!ggml_can_fuse(graph, i, ops, 2)) return nullptr;
    const auto * rms = graph->nodes[i];
    const auto * output = graph->nodes[i + 1];
    const auto * input = rms->src[0];
    // Preserve source order in the vector multiply and require a broadcast vector.
    if (output->src[0] != rms || output->view_src) return nullptr;
    const auto * weight = output->src[1];
    for (const auto * tensor : {rms, output, input, weight}) {
        if (!single_rms_mul_f32(tensor, id)) return nullptr;
    }

    const int64_t width = input->ne[0];
    if (width < 512 || width > 16384 || width % 512 != 0 || !ggml_is_matrix(input) ||
            input->ne[1] <= 0 || input->ne[1] > INT_MAX / 4 / width ||
            !ggml_are_same_shape(rms, input) || !ggml_is_vector(weight) || weight->ne[0] != width ||
            single_rms_mul_parallel((int)input->ne[1], mode) != queue_parallel) return nullptr;
    float epsilon;
    std::memcpy(&epsilon, rms->op_params, sizeof(epsilon));
    if (!std::isfinite(epsilon) || epsilon <= 0.0f) return nullptr;

    // GGML can assign the same allocation to the input and both results. The
    // existing library operation saves that input before writing the final result.
    if (rms->data == input->data) {
        if (output->data != input->data) return nullptr;
    } else if (!single_rms_mul_disjoint(rms, input)) {
        return nullptr;
    }
    if ((output->data != input->data && !single_rms_mul_disjoint(output, input)) ||
            (output->data != rms->data && !single_rms_mul_disjoint(output, rms)) ||
            !single_rms_mul_disjoint(rms, weight) || !single_rms_mul_disjoint(output, weight)) return nullptr;
    return weight;
}

static bool single_rms_mul_execute(backend_context * ctx, const ggml_cgraph * graph, int i, bool queue_parallel = false) {
    const auto * weight = single_rms_mul_weight(graph, i, ctx->id, std::getenv("KUNLUN_RMS_NORM"), queue_parallel);
    if (!weight) return false;
    const auto * rms = graph->nodes[i];
    const auto * output = graph->nodes[i + 1];
    const auto * input = rms->src[0];
    float epsilon;
    std::memcpy(&epsilon, rms->op_params, sizeof(epsilon));
    if (ctx->activation.enabled) {
        activation_write(ctx, rms);
        activation_write(ctx, output);
    }
    K200_DIAG_SCOPE(rms_mul_diag, "xpu.node", "RMS_NORM_MUL", output->name, 0, ctx->id);
    kunlun::diagnostic_tensor(output->name, output->ne);
    kunlun::kv_max_invalidate(ctx->id, rms->data, ggml_nbytes(rms));
    kunlun::kv_max_invalidate(ctx->id, output->data, ggml_nbytes(output));
    const int count = ggml_nelements(output);
    const int width = input->ne[0];
    if (queue_parallel) {
        // Both submits use the same default stream. Keep the existing partial
        // RMS drain and only defer the drain after the completed RMS stage.
        check(kunlun::elementwise_submit(ctx->ew, ctx->id, rms->data, input->data, input->data,
                count, width, count, kunlun::ElementwiseOp::rms_norm, epsilon));
        check(kunlun::elementwise_submit(ctx->ew, ctx->id, output->data, rms->data, weight->data,
                count, width, width, kunlun::ElementwiseOp::multiply, 0.0f));
        check(kunlun::wait());
        ++ctx->rms_mul_queued;
    } else {
        kunlun::elementwise(ctx->ew, ctx->id, output->data, input->data, weight->data,
                count, width, width, kunlun::ElementwiseOp::rms_norm_mul, epsilon);
        ++ctx->rms_mul_calls;
    }
    return true;
}
