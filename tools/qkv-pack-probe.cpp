// Compare byte-packed QKV weights with three projections on the same backend.
// This is an offline probe; it does not change model loading or inference.
#include "backend.h"
#include "ggml-cpp.h"
#include "gguf-weights.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static bool check_qkv(ggml_backend_t backend, const GGUFModel & model, const std::string & stem, int tokens) {
    constexpr int nodes = 64;
    const size_t arena = ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false);
    ggml_context_ptr ctx(ggml_init({ arena, nullptr, true }));
    if (!ctx) {
        return false;
    }

    std::array<ggml_tensor *, 3> weights{}, separate{}, sliced{};
    std::array<const uint8_t *, 3> source{};
    int64_t k = 0, width = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto name = stem + ".attn_" + "qkv"[i] + ".weight";
        auto * tensor = ggml_get_tensor(model.meta, name.c_str());
        if (!tensor || tensor->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(tensor) ||
            (k != 0 && k != tensor->ne[0])) {
            std::fprintf(stderr, "%s: unsupported weight geometry\n", name.c_str());
            return false;
        }
        k = tensor->ne[0];
        width += tensor->ne[1];
        weights[i] = ggml_new_tensor_2d(ctx.get(), tensor->type, k, tensor->ne[1]);
        source[i] = model.mapping + model.data_offset
                    + gguf_get_tensor_offset(model.gguf, gguf_find_tensor(model.gguf, name.c_str()));
    }

    auto * packed = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, k, width);
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, tokens);
    auto * combined = ggml_mul_mat(ctx.get(), packed, input);
    auto * graph = ggml_new_graph_custom(ctx.get(), nodes, false);
    size_t offset = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        separate[i] = ggml_mul_mat(ctx.get(), weights[i], input);
        auto * view = ggml_view_2d(ctx.get(), combined, weights[i]->ne[1], tokens, combined->nb[1], offset);
        // With more than one column the view's stride still spans all QKV
        // rows. Materialize only for this comparison's contiguous readback.
        if (ggml_is_contiguous(view) != (tokens == 1)) {
            return false;
        }
        sliced[i] = tokens == 1 ? view : ggml_cont(ctx.get(), view);
        ggml_build_forward_expand(graph, separate[i]);
        ggml_build_forward_expand(graph, sliced[i]);
        offset += (size_t) weights[i]->ne[1] * sizeof(float);
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    offset = 0;
    std::vector<uint8_t> bytes(ggml_nbytes(packed));
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto size = ggml_nbytes(weights[i]);
        std::memcpy(bytes.data() + offset, source[i], size);
        ggml_backend_tensor_set(weights[i], source[i], 0, size);
        offset += size;
    }
    ggml_backend_tensor_set(packed, bytes.data(), 0, bytes.size());

    std::vector<float> activation((size_t) ggml_nelements(input));
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = (float) ((int) ((i * 37 + i / (size_t) k * 13) % 251) - 125) / 131.f;
    }
    ggml_backend_tensor_set(input, activation.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto size = ggml_nbytes(separate[i]);
        std::vector<float> a(size / sizeof(float)), b(a.size());
        ggml_backend_tensor_get(separate[i], a.data(), 0, size);
        ggml_backend_tensor_get(sliced[i], b.data(), 0, size);
        if (a != b || std::memcmp(a.data(), b.data(), size) != 0) {
            std::fprintf(stderr, "%s columns=%d projection=%c: mismatch\n", stem.c_str(), tokens, "qkv"[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "Usage: qkv-pack-probe <talker.gguf> [backend-name]\n");
        return 2;
    }
    if (argc == 3) {
        ggml_backend_load_all();
    }
    ggml_backend_ptr backend(argc == 3 ? ggml_backend_init_by_name(argv[2], nullptr) : cpu_backend_new(4));
    if (!backend) {
        std::fprintf(stderr, "Requested backend is unavailable\n");
        return 1;
    }
    GGUFModel model = {};
    if (!gf_load(&model, argv[1])) {
        return 1;
    }
    struct Close {
        GGUFModel & model;
        ~Close() { gf_close(&model); }
    } close { model };

    for (const auto * group : { "talker", "code_pred" }) {
        const auto key = std::string("qwen3-tts.") + group + ".block_count";
        const uint32_t layers = gf_get_u32(model, key.c_str());
        if (layers == 0 || layers > 64) {
            return 1;
        }
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const auto stem = std::string(group) + ".blk." + std::to_string(layer);
            for (int tokens : { 1, 2, 8, 9 }) {
                if (!check_qkv(backend.get(), model, stem, tokens)) {
                    return 1;
                }
            }
        }
        std::printf("%s/%s: %u layers exact for 1, 2, 8 and 9 columns\n", ggml_backend_name(backend.get()), group, layers);
    }
    return 0;
}
