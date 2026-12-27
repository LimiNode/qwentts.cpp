#pragma once
// Build one immutable FP32 lookup per single-token predictor step. Keep
// get_rows -> single-column mul_mat -> optional bias on the model backend:
// projecting the whole vocabulary in one GEMM can change the reduction.
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

static ggml_tensor * mtp_project(ggml_context * ctx, ggml_tensor * w, ggml_tensor * bias, ggml_tensor * x) {
    if (!w) {
        return x;
    }
    ggml_tensor * h = ggml_mul_mat(ctx, w, x);
    return bias ? ggml_add(ctx, h, bias) : h;
}

// Reuse a small graph of independent single-column projections. Each branch
// scatters its result into a distinct row; there is no device readback.
static bool mtp_fill_table(ggml_backend_t backend, ggml_tensor * w, ggml_tensor * bias,
                           ggml_tensor * embedding, ggml_tensor * table) {
    if (!w || !embedding || !table || table->type != GGML_TYPE_F32 || !ggml_is_matrix(w) ||
        !ggml_is_matrix(embedding) || !ggml_is_matrix(table) || w->ne[0] != embedding->ne[0] ||
        w->ne[1] != table->ne[0] || embedding->ne[1] != table->ne[1] ||
        (bias && (!ggml_is_vector(bias) || bias->ne[0] != w->ne[1]))) {
        return false;
    }

    constexpr int width = 64;
    constexpr int nodes = width * 6 + 16;
    const int64_t vocab = embedding->ne[1];
    if (vocab < 1 || vocab > INT32_MAX) {
        return false;
    }

    const size_t bytes = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
    for (int64_t start = 0; start < vocab;) {
        const auto count = (int) std::min<int64_t>(width, vocab - start);
        ggml_context_ptr ctx(ggml_init({ bytes, nullptr, true }));
        if (!ctx) {
            return false;
        }
        auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);
        auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, count);
        ggml_set_input(ids);
        for (int i = 0; i < count; ++i) {
            auto * id = ggml_view_1d(ctx.get(), ids, 1, (size_t) i * sizeof(int32_t));
            auto * x = ggml_get_rows(ctx.get(), embedding, id);
            auto * row = mtp_project(ctx.get(), w, bias, x);
            ggml_build_forward_expand(graph, ggml_set_rows(ctx.get(), table, row, id));
        }

        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            if (!ggml_backend_supports_op(backend, ggml_graph_node(graph, i))) {
                return false;
            }
        }
        ggml_backend_buffer_ptr scratch(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!scratch) {
            return false;
        }
        std::vector<int32_t> indices((size_t) count);
        for (; start + count <= vocab; start += count) {
            std::iota(indices.begin(), indices.end(), (int32_t) start);
            ggml_backend_tensor_set(ids, indices.data(), 0, ggml_nbytes(ids));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
    }
    return true;
}
