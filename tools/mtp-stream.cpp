// Diagnostic for the native streaming ABI. Models and references are caller-owned.
// stdin: one UTF-8 "seed cap language text" row per request. Width 2 is a
// correctness control only; the log must confirm simultaneous slot admission.
#include "qwen.h"
#include "rvq-file.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Take {
    std::string text, language;
    int64_t seed = 0;
    int cap = 0;
    Clock::time_point start;
    std::vector<float> pcm;
    double first_ms = -1, wall_ms = -1;
    int chunks = 0;
    qt_synthesis_metrics m{};
    qt_finish_reason finish = QT_FINISH_UNKNOWN;
    qt_status status = QT_STATUS_GENERATE_FAILED;
};

static bool receive(const float * samples, int n, void * user) {
    auto & t = *static_cast<Take *>(user);
    if (!samples || n < 1 || n > 8 * 1920 || t.pcm.size() + (size_t)n > (size_t)t.cap * 1920) {
        return false;
    }
    if (t.chunks++ == 0) {
        t.first_ms = since(t.start);
    }
    t.pcm.insert(t.pcm.end(), samples, samples + n);
    return true;
}

int main(int argc, char ** argv) try {
    if (argc != 8 || (std::string(argv[6]) != "1" && std::string(argv[6]) != "2")) {
        std::fprintf(stderr, "Usage: mtp-stream talker.gguf codec.gguf spk.f32 ref.rvq ref.txt width output_dir\n");
        return 2;
    }
    const size_t width = (size_t) (argv[6][0] - '0');
    std::vector<Take> cases;
    std::string line;
    while (std::getline(std::cin, line)) {
        Take t;
        std::istringstream input(line);
        if (!(input >> t.seed >> t.cap >> t.language) || t.seed < 0 || t.cap < 1 ||
            t.cap > 128 || input.get() != ' ' || !std::getline(input, t.text) ||
            t.text.empty() || t.text.find('\0') != std::string::npos || cases.size() >= 128) {
            throw std::runtime_error("invalid input row");
        }
        cases.push_back(std::move(t));
    }
    if (cases.empty() || cases.size() % width != 0 || (width == 2 && cases.size() != 2)) {
        throw std::runtime_error("invalid request count");
    }
    std::ifstream ref(argv[5], std::ios::binary);
    const std::string prompt((std::istreambuf_iterator<char>(ref)), {});
    std::ifstream spk(argv[3], std::ios::binary);
    std::vector<float> speaker(2048);
    std::vector<int32_t> codes;
    int frames = 0;
    if (!spk.read(reinterpret_cast<char *>(speaker.data()), 2048 * sizeof(float)) ||
        spk.peek() != EOF || prompt.empty() || prompt.find('\0') != std::string::npos ||
        !rvq_read_file(argv[4], 16, 11, codes, &frames) || frames < 1) {
        throw std::runtime_error("invalid ICL inputs");
    }
    for (float v : speaker) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("invalid speaker vector");
        }
    }
    std::filesystem::path folder(argv[7]);
    if (!std::filesystem::create_directory(folder)) {
        throw std::runtime_error("output already exists");
    }
    qt_init_params init{};
    qt_init_default_params(&init);
    init.talker_path = argv[1];
    init.codec_path  = argv[2];
    init.max_batch   = (int)width;
    const auto start = Clock::now();
    std::unique_ptr<qt_context, decltype(&qt_free)> ctx(qt_init(&init), qt_free);
    const double load_ms = since(start);
    if (!ctx || qt_num_codebooks(ctx.get()) != 16) {
        throw std::runtime_error(qt_last_error());
    }
    std::printf("ready %s %.6f %d\n", qt_version(), load_ms, frames);
    std::fflush(stdout);
    qt_tts_params defaults{};
    if (qt_tts_default_params_ex(&defaults, sizeof(defaults)) != QT_STATUS_OK) {
        throw std::runtime_error(qt_last_error());
    }
    defaults.ref_spk_emb = speaker.data();
    defaults.ref_spk_dim = (int)speaker.size();
    defaults.ref_codes   = codes.data();
    defaults.ref_T       = frames;
    defaults.ref_text    = prompt.c_str();
    defaults.on_chunk    = receive;
    auto run = [&](size_t i) {
        Take & t = cases[i];
        qt_tts_params p = defaults;
        p.seed = t.seed;
        p.max_new_tokens = t.cap;
        p.lang = t.language.c_str();
        p.text = t.text.c_str();
        p.on_chunk_user_data = &t;
        t.start = Clock::now();
        t.status = qt_synthesize(ctx.get(), &p, nullptr);
        t.wall_ms = since(t.start);
        t.finish = qt_last_finish_reason();
        qt_last_synthesis_metrics(&t.m, sizeof(t.m));
        if (t.status != QT_STATUS_OK) {
            std::fprintf(stderr, "request %zu: %s\n", i, qt_last_error());
        }
    };

    for (size_t i = 0; i < cases.size(); i += width) {
        for (size_t j = i; j < i + width; ++j) {
            cases[j].pcm.reserve((size_t)cases[j].cap * 1920);
        }
        std::fprintf(stderr, "[Probe] start=%zu\n", i);
        if (width == 1) {
            run(i);
        } else {
            // Stagger the second enqueue within the first cold admission.
            // Verify in the trace that both joined before the first decode.
            std::thread second([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                run(1);
            });
            run(0);
            second.join();
        }
        for (size_t j = i; j < i + width; ++j) {
            const auto & t = cases[j];
            const auto & m = t.m;
            if (t.status != QT_STATUS_OK || m.abi_version != QT_ABI_VERSION || m.n_frames < 1 ||
                m.n_frames > t.cap || t.pcm.size() != (size_t)m.n_frames * 1920 || t.first_ms < 0 ||
                (t.finish != QT_FINISH_EOS && t.finish != QT_FINISH_MAX_TOKENS)) {
                throw std::runtime_error("incomplete stream");
            }
            for (float v : t.pcm) {
                if (!std::isfinite(v)) {
                    throw std::runtime_error("nonfinite PCM");
                }
            }
            std::ofstream out(folder / (std::to_string(j) + ".f32"), std::ios::binary);
            out.write(reinterpret_cast<const char *>(t.pcm.data()), (std::streamsize)(t.pcm.size() * sizeof(float)));
            out.close();
            if (!out) {
                throw std::runtime_error("failed PCM write");
            }
            std::printf("take %zu %d %d %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                        j, (int)t.finish, m.n_frames, t.chunks, t.first_ms, t.wall_ms, m.prompt_build_ms,
                        m.prefill_ms, m.ttfa_ms, m.talker_ms, m.predictor_ms, m.host_ms, m.codec_ms,
                        m.pipeline_total_ms);
            std::fflush(stdout);
        }
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "probe failed: %s\n", e.what());
    return 1;
}
