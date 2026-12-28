#include "backend.h"
#include "gguf-weights.h"
#include "mtp-lookup.h"
#include "timer.h"

#include <cmath>

#include <cstdio>
#include <cstring>

static bool check_rows(ggml_backend_t backend, ggml_tensor * w, ggml_tensor * bias,
                       ggml_tensor * embedding) {
    constexpr size_t nodes = 32;
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * nodes + 2 * ggml_graph_overhead_custom(nodes, false),
                                    nullptr, true }));
    if (!ctx) {
        return false;
    }
    const auto hidden = w->ne[1];
    const auto vocab = embedding->ne[1];
    auto * table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hidden, vocab);
    auto * id = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    auto * x = ggml_get_rows(ctx.get(), embedding, id);
    auto * expected = ggml_mul_mat(ctx.get(), w, x);
    if (bias) {
        expected = ggml_add(ctx.get(), expected, bias);
    }
    auto * actual = ggml_get_rows(ctx.get(), table, id);
    auto make_graph = [&](ggml_tensor * output) {
        auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);
        ggml_build_forward_expand(graph, output);
        return graph;
    };
    auto * dense = make_graph(expected);
    auto * lookup = make_graph(actual);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf || mtp_project(ctx.get(), nullptr, nullptr, x) != x ||
        mtp_fill_table(backend, w, bias, embedding, w)) {
        return false;
    }
    Timer timer;
    if (!mtp_fill_table(backend, w, bias, embedding, table)) {
        return false;
    }
    const double precompute_ms = timer.ms();
    std::vector<float> a((size_t) hidden), b((size_t) hidden);
    double dense_ms = 0, lookup_ms = 0;
    for (int32_t token = 0; token < vocab; ++token) {
        ggml_backend_tensor_set(id, &token, 0, sizeof(token));
        timer.reset();
        if (ggml_backend_graph_compute(backend, dense) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(expected, a.data(), 0, ggml_nbytes(expected));
        dense_ms += timer.ms();
        timer.reset();
        if (ggml_backend_graph_compute(backend, lookup) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(actual, b.data(), 0, ggml_nbytes(actual));
        lookup_ms += timer.ms();
        if (std::memcmp(a.data(), b.data(), ggml_nbytes(actual)) != 0 ||
            !std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); })) {
            std::fprintf(stderr, "MTP lookup mismatch: %s bias=%d token=%d\n", ggml_type_name(w->type), bias != nullptr, token);
            return false;
        }
    }
    std::printf("%s/%s bias=%d rows=%lld init_ms=%.3f dense_ms=%.3f lookup_ms=%.3f\n",
                ggml_backend_name(backend), ggml_type_name(w->type), bias != nullptr,
                (long long) vocab, precompute_ms, dense_ms, lookup_ms);
    return true;
}

// Use non-repeating rows and an incomplete final chunk. Compare against
// one isolated backend graph per token, including quantized embeddings.
static bool check_table(ggml_backend_t backend, ggml_type type, bool use_bias) {
    constexpr int width = 64, hidden = 32, vocab = 139;
    constexpr size_t nodes = 32;
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead() * nodes, nullptr, true }));
    if (!ctx) {
        return false;
    }
    auto * w = ggml_new_tensor_2d(ctx.get(), type, width, hidden);
    auto * embedding = ggml_new_tensor_2d(ctx.get(), type, width, vocab);
    auto * bias = use_bias ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, hidden) : nullptr;
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        return false;
    }
    for (auto * tensor : { w, embedding, bias }) {
        if (!tensor) {
            continue;
        }
        std::vector<float> values((size_t) ggml_nelements(tensor));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = ((float) ((i * 197 + i / width * 19) % 257) - 128.0f) / 113.0f;
        }
        std::vector<uint8_t> data(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, values.data(), data.data(), 0, tensor->ne[1], tensor->ne[0], nullptr);
        ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
    }
    return check_rows(backend, w, bias, embedding);
}

static bool check_model(ggml_backend_t backend, const char * path) {
    GGUFModel model = {};
    if (!gf_load(&model, path)) {
        return false;
    }
    struct Guard {
        GGUFModel & model;
        ~Guard() { gf_close(&model); }
    } guard { model };
    const int count = (int) gf_get_u32(model, "qwen3-tts.num_code_groups") - 2;
    if (count < 1 || count > 64) {
        return false;
    }
    WeightCtx weights;
    wctx_init(&weights, count + 2);
    struct WeightGuard {
        WeightCtx & weights;
        ~WeightGuard() { wctx_free(&weights); }
    } weight_guard { weights };
    auto * w = gf_load_tensor(&weights, model, "code_pred.mtp_proj.weight");
    auto * bias = gf_try_load_tensor(&weights, model, "code_pred.mtp_proj.bias");
    std::vector<ggml_tensor *> embeddings;
    for (int i = 0; i < count; ++i) {
        embeddings.push_back(gf_load_tensor(&weights, model, "code_pred.codec_embd." + std::to_string(i) + ".weight"));
    }
    if (!wctx_alloc(&weights, backend)) {
        return false;
    }
    for (auto * embedding : embeddings) {
        if (!check_rows(backend, w, bias, embedding)) {
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc > 3) {
        std::fprintf(stderr, "Usage: test-mtp-lookup [talker.gguf [backend-name]]\n");
        return 2;
    }
    if (argc == 3) {
        ggml_backend_load_all();
    }
    ggml_backend_ptr backend(argc == 3 ? ggml_backend_init_by_name(argv[2], nullptr)
                                       : cpu_backend_new(4));
    if (!backend) {
        return 1;
    }
    if (argc >= 2) {
        try {
            return check_model(backend.get(), argv[1]) ? 0 : 1;
        } catch (const std::exception & error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
        if (!check_table(backend.get(), type, false) || !check_table(backend.get(), type, true)) {
            return 1;
        }
    }
    return 0;
}
