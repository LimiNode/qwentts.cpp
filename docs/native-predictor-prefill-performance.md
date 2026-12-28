
# Native Predictor and prefill performance investigation

Status: CPU and CMP 50HX measurements of the opt-in Predictor experiment,
December 2026. Warm synthesis took 0.58% less time on Base and 1.11% less
on RU-stress; startup was slower. Defaults, engine ABI, codec sampling,
model files and the Bridge engine pin are unchanged.

## MTP projections: exact single-lane lookup

The first Predictor pass projects two dynamic columns, one containing the
Talker state. It is unchanged. For passes 1–14, a single-lane request projects
an embedding selected solely by its codebook and token. Load-time construction
uses `get_rows -> mul_mat -> add bias` on the model backend, in chunks of
independent one-column operations. It does not convert the operation to a
multi-column GEMM or reduce the FP32 output to FP16. Only the single-lane
graphs use the tables. Batched graphs and checkpoints without this projection
use the original path.

Set `QWEN_TTS_MTP_LOOKUP=1` in the experimental process before model load.
Unset it (or use `0`) for baseline. A failure to build the explicitly requested
tables fails model initialization. For the 1.7B Q8_0 geometry the resident payload
is 117,440,512 bytes (14 × 2048 × 1024 FP32) plus temporary graph storage.
Precomputation pays for 28,672 projections before the first synthesis. Keep
that cost in startup measurements; the warm-path benefit is not a cold-path
benefit.

### CPU evidence and reproduction

Built from master `91052c1ac79790532fb591da51a08bc78a2eb51a` plus this change,
with GGML `c044c6f03892f9d5e98213b05f8afea1f8b0d3c9`, Windows x64, MSVC 19.44,
Ninja Release, GGML CPU AVX2, CUDA off, Xeon E5-2696 v3. Model-free tests check
556 rows in FP32/Q8_0 with and without bias, including multiple chunks and an
incomplete last chunk. The optional GGUF probe checks all 28,672 rows,
including finite values and byte comparison, on the pinned Base Q8_0:
`4b9a33a236908dd9435a42f7a396e38038329d053b704342a6413c08544c4fda`.
The timings printed by the probe include one graph execution and readback
per row; they are not whole-Predictor timings.

```powershell
# From an x64 MSVC developer environment.
cmake -S . -B .build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DQWEN_SHARED=ON
cmake --build .build/cpu --target qwen qwen-tts test-mtp-lookup
ctest --test-dir .build/cpu -R '^(mtp_lookup|mmq_probe_cpu)$' --output-on-failure
.build/cpu/test-mtp-lookup.exe <base-talker.gguf>
```

A bounded seed-64 RU-stress Q8_0 comparison (`ru-yes.txt`, max-new 8, aligned
ICL, separate processes) preserves four frames × all sixteen codebooks,
natural EOS, and all 7,680 mono FP32 samples at 24 kHz. Each WAV is 30,764
bytes, SHA-256 `41981e56838d6cdf8843d5b4cea50a559e40b75f686007b8f5b0cb6c4a8015a4`.
The ON run spent 4.077 seconds building the lookup in addition to loading the
model. This comparison is for correctness, not a latency or speech-quality
qualification. Payloads are local in the Bridge workspace under
`.tmp/base-acceptance/native-mtp-cpu-20261227/`.

Four additional alternating-order CPU OFF/ON pairs matched every code,
termination reason and the entire FP32 PCM. Deliberate eight-frame caps are
parity controls, not evidence that these utterances finished naturally.

| Model / input | Seed | Frames / termination | FP32 PCM SHA-256 |
| --- | ---: | --- | --- |
| Base / `ru-yes.txt` | 64 | 8 / max_tokens | `472d7d659ba3a3b0d45d8ee0f9ca6bfcef0ff5580411baca751b374f78243f27` |
| Base / `en-unseen.txt` | 83 | 8 / max_tokens | `c3c063db183c70fc0176846db191b83a71073ab593f6a08670c0431e4b1309ca` |
| RU-stress / `ru-yes.txt` | 83 | 2 / natural_eos | `3e5efa492e4ebcdd9771f4f6d386b683325e4f22ada553ab8e60a9497a8c1267` |
| RU-stress / `ru-two-sentences.txt` | 64 | 8 / max_tokens | `3898cbcbc7c205aa84b94780f9028224d785f9a6e380710097adf03165946160` |

Inputs: RU-stress talker
`f4672741608d145fae169075cb0ec775a5382cbe9183eccb59c7ab9cc4797427`, shared codec
`1883beeed99348fc35e23dd225e9082f93f6f8c109330a33d935baa8acdbfd94`. Use the
archived original voice embedding/transcript under
`prefill-latency-20261121/prefix-full-base-002/inputs` and the prepared codec
history under `engine51-gpu-cmp50hx-20261124/run-001/inputs/reference.rvq`.
Set `GGML_BACKEND=CPU` and `QWEN_TTS_FULL_AR_TRACE=1` for correctness, then
run `qwen-tts --seed 64 --lang Russian --max-new 8 --format wav32` with the
usual split model and prepared reference arguments, once OFF and once ON.
Compare `[ARTrace] predictor`, finish reason, frame count and WAV bytes;
do not do a timing comparison with trace output enabled.

Input SHA-256 (exact bytes):

```text
4119368fc3a673c29187bbef0c48d3c789e6f05390bae61f3303c4f10ea38698  speaker.f32
e1e6fe3cd4561d3c895e23834b44737e4bdc3b9fd92bf2f1f703bef8272e43f4  reference.txt
e64a0a71a368237c3414e98daeab9b6a81502e924329fbea84bdf06028bfa323  reference.rvq
27b3333fedf5a4f3c6bfb0546b04e760080752b4a36a79fa743eb1e9ab16179d  ru-yes.txt
674140bc91c13cc5db422be52fe17e2fb1d6bf92113c4b344281b5bf1b6d284f  ru-two-sentences.txt
ae9f3549a374efd65ce6097383a6471b4c04e6cabadc948ec3ebfaa62f9387ee  en-unseen.txt
```

### GPU gate

1. On the approved device only, freeze DLL hashes, compiler/SM architecture,
   driver, model/reference hashes, frontend state, sampler, text and seeds.
   Run the all-row probe on the exact resident GGUF with the backend name
   explicitly selected (for example `CUDA0` after limiting visible devices to
   the authorized UUID). Check the full lookup plus the original CUDA-graph
   path. CPU parity does not predict every CUDA dispatch/fusion or batch shape.
2. With the lookup OFF and ON, confirm all 16 codes and EOS/frames/sample counts
   on paired Base and RU-stress requests; require byte equality of raw FP32 PCM.
   Include short and long requests, different seeds and an A/B/A sequence
   in each warmed worker, plus a batch-width control. Compare dumps at the
   first divergent operation if exactness fails; do not time mismatched runs.
3. With tracing OFF and one worker resident at a time, compare cold load and
   warmup separately from shuffled warm pairs. Retain raw per-case first PCM,
   prefill, Talker/step, Predictor/frame, codec, RTF, and peak device memory.
   Report first PCM p50/p95; the CLI's first frame-code timestamp is not first
   PCM. Do not mix in altered weights, cache modes, unrelated sampler changes,
   or a different GGML rev. No performance number here substitutes for this.

### CMP 50HX: measured 2026-12-28

**A small steady-state saving, no material improvement to first PCM.**
Keep lookup opt-in. The modest saving does not justify a default change
for short-lived processes. Here “RU” is the **full-strength** control,
not a new adapter, and this is the native engine, not Bridge or Python.

| Warm metric, OFF → ON | Base Q8_0 | RU-stress Q8_0 |
| --- | ---: | ---: |
| First PCM p50, ms | 180.24 → 179.97 | 179.88 → 179.86 |
| First PCM p95, ms | 181.32 → 181.30 | 181.33 → 181.21 |
| Prefill p50, ms | 153.52 → 153.37 | 153.53 → 153.57 |
| Talker, ms/frame | 5.997 → 5.994 | 6.010 → 5.995 |
| Predictor, ms/frame | 10.801 → 10.663 | 10.905 → 10.648 |
| Codec, ms/frame | 5.148 → 5.148 | 5.118 → 5.115 |
| Overall RTF | 0.30842 → 0.30663 | 0.31155 → 0.30810 |
| Mean wall time/request, ms | 1505.10 → 1496.34 | 1430.03 → 1414.18 |
| Wall time saved / throughput gain | 0.58% / 0.59% | 1.11% / 1.12% |
| Predictor time saved | 1.28% | 2.36% |
| Pairs with faster completion | 29/32 | 28/32 |
| Pairs with faster first PCM | 17/32 | 19/32 |

Four matched blocks of eight timed requests per model. Four texts recur
at two seeds, so these are **not 32 independent prompts**. By block:

| OFF/ON order | Base wall saving | RU wall saving |
| --- | ---: | ---: |
| 0: OFF first | 0.79% | 1.05% |
| 1: ON first | 0.24% | 1.17% |
| 2: ON first | 0.61% | 1.20% |
| 3: OFF first | 0.69% | 1.01% |

Omitting any one block leaves 0.51–0.70% for Base and 1.08–1.14% for RU.
Counting only natural EOS requests gives 0.45% and 1.16%, respectively.
This is evidence on this device and corpus only; the ordering of first PCM
varied, and the p95 here is just the second slowest observation.

| Startup (four new timing processes per setting), median ms unless noted | Base OFF → ON | RU OFF → ON |
| --- | ---: | ---: |
| `qt_init` | 3064.6 → 3613.6 | 3016.3 → 3539.1 |
| Of which, table construction | 0 → 524.5 | 0 → 513.5 |
| First PCM of first request, including init | 4609.6 → 5146.7 | 4547.1 → 5059.7 |
| Three warmup calls, excluding init | 5897.7 → 5901.0 | 5748.6 → 5718.7 |
| Sampled peak device memory, MiB (single-lane timing) | 3664 → 3776 | 3664 → 3776 |

“Cold” means a fresh model context and process, **not** cold disk caches.
Table construction is included in load, not an additional charge on top.
At the measured frame-weighted rates, table cost alone breaks even at
about **292 s** of generated audio for Base and **149 s** for RU
(`table_ms / (wall_ms_per_frame_off - wall_ms_per_frame_on) × 0.08`).
This extrapolates beyond a single measured session; do not assume it applies
to a different prompt mix or device. The sampled difference agrees with
the 112 MiB payload; the highest supervisor reading across all modes,
including batch, was 4,875,878,400 bytes.

#### Exactness and timing procedure

- Tested engine `4af9c84b0c7971b827f1ebc70993ef315ab03915` with the GGML
  pin above, MSVC 19.44 Release, CUDA 13.3 sm75 with graphs, OpenMP on,
  18 CPU threads, driver 581.94, one CMP 50HX. Same DLL for OFF and ON:
  `a7bb9603e004b09fad34c9505163da81280ef1fdd412f5efef9ada7e94ea5877`.
  GGML CUDA DLL: `a2f7fb0c0e9f97887fc1601a0a6efe11d998b3dba718faaab24a5dcf7e5a8606`.
- On each model, all 14 × 2,048 Q8_0+bias projections matched the
  original CUDA0 path byte for byte. Then 12 single-lane and two overlapping
  batch requests per model matched OFF vs ON: every one of 1,342 paired
  frames × 16 books, finish reasons, chunks and raw 24 kHz mono FP32 PCM.
  The short A returned identically after the longer B and at the end.
  Both batch slots were admitted before the first decode. The batch path
  is a negative control; it still uses the original projection.
- Only then: tracing off. Four blocks, one fresh process per arm, three
  excluded warmups in each, then the same shuffled order in each pair.
  All 176 timing-session calls, including warmups, matched their traced
  PCM, frames and finish reason. No claim to trace codes while tracing is
  disabled. There were 1,952 paired timed frames for Base and 1,836 for
  RU, with 20 natural EOS and 12 deliberate caps per model and setting.
  Caps are performance controls, not evidence of speech completeness.
- [Per-request measurements](mtp-cmp50hx-20261228-metrics.csv) and
  [process measurements](mtp-cmp50hx-20261228-sessions.csv) include
  all calls and starts, including controls. Join on model, mode, lookup.
  Use only `time0`–`time3`, zero-based index ≥3, for warm estimates.
  Use the median and nearest-rank p95 of `first_ms` (first PCM callback),
  **not** `ttfa_ms` (engine). RTF is Σwall_ms / (80 × Σframes); per-frame
  costs use the same frame weighting. Saving = 1 − ON/OFF. Output writes
  follow `qt_synthesize` and are outside the wall timer. The code hash is
  SHA-256 of compact JSON with no whitespace, frame-major then book-major.
- The private Bridge run root is
  `.tmp/base-acceptance/mtp54-cmp50hx-20261228-001/`.
  Local `bench/plan.json` SHA-256 is
  `a6b52a1684e00360506ecc60f3da83af185361e4144f717e86d23a9b75b61006`;
  `bench/complete.json` SHA-256 is
  `97607eff0e80f264eebf0707be9ba43c998bd89226648c269a7697565723b235`.
  Logs and PCM are local, not distributed. This benchmark used 499.891 s
  inside a shared 1,300.265 s window. Minimum Windows commit headroom
  during the benchmark was 26.53 GiB, with a one-time 32 GiB admission
  threshold and an 8 GiB stop limit. No second GPU or overlapping models.

#### Reproduce on a separately authorized device

Use the model and ICL hashes in the CPU section. Keys `short`, `long`,
`english` point to the three text files there, and `mgu` is `original.txt`
(SHA-256 `d917e809733280d0fcc4603828e8253593839a22e29161216868f18ef4ba8a5e`).
Use exact bytes, no frontend, guard or additional sampling options. The
[stream capture client](../tools/mtp-stream.cpp) is an optional shared-ABI
diagnostic built separately from the model. Its source is byte-identical
to the one compiled directly against the tested DLL. Use ASCII filesystem
paths for this diagnostic on Windows; spoken text is UTF-8.

For each session, feed UTF-8 lines without BOM, in CSV index order:
`<seed> <cap> <language> <text>` (English for `english`, Russian otherwise).
Use binary stdin redirection from a prepared file, not a recoding shell
pipeline. Supply existing local inputs and a fresh output directory per
process. Width 2 is for `batch` only. Require the admission check in its
log; the enqueue stagger alone does not guarantee a batch. For example,
in an x64 MSVC shell with CUDA on PATH, after restricting visible devices
to the approved UUID and clearing unrelated QWEN/GGML overrides:

```powershell
cmake -S . -B .build/cmp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=ON -DQWEN_SHARED=ON
cmake --build .build/cmp --target test-mtp-lookup mtp-stream
$env:GGML_BACKEND = 'CUDA0'
.build/cmp/test-mtp-lookup.exe $Talker CUDA0
```

For each OFF/ON process set `QWEN_TTS_MTP_LOOKUP` to 0/1 respectively.
Set `QWEN_TTS_FULL_AR_TRACE=1` for `check` and `batch`; leave it **unset**
for timing. Example from a Python harness with already prepared UTF-8 rows:

```python
subprocess.run(
    [".build/cmp/mtp-stream.exe", talker, codec, speaker, rvq, prompt,
     str(width), new_pcm_dir],
    input=rows_bytes, stdout=out_file, stderr=log_file, check=True,
    env=session_env, timeout=210,
)
```

## Prefill: archived MMQ / Stream-K result

The [November differential](https://github.com/LimiNode/qwen3-tts-bridge-cpp/blob/2f664fbba3a6d856bdd4c67799f65b26f3d2b8b6/docs/reports/native-prefill-differential-20261121.md)
already matched the incoming attention-normalized activations and KV restore.
The CPU probe in this fork binds the archived results, analyses and FP32 taps
by SHA-256, rejects inconsistent shapes and checks differences per **prompt
position**, not just the aggregate number of changed elements.

```powershell
python tools/qwen_mmq_probe.py <path-to-prefill-differential-20261121>
```

Audit of the original CMP 50HX captures (engine diagnostic `e4b44286`, GGML
`c044c6f0`): four equal-shape controls were exact. All 12 actual cache hits
matched incoming attention-norm bytes. The changed Q positions were:

| Run | Cached rows | Q changed rows (zero-based, half-open) | Numeric values per hit |
| --- | ---: | --- | ---: |
| `ru-default-001` | 86 | [128,166) | 55,903 |
| `ru-aligned64-001` | 64 | [128,160) | 47,115 |
| `base-default-001` | 86 | [128,166) | 55,807 |
| `ru-route-default-001` | 86 | [128,166) | 55,903 |

No different bytes outside the predicted intervals. The two RU default/aligned
runs also match their full-input Q projections and the two suffix Q projections
over the overlap [128,160), in all three hits. No CUDA execution was needed.

The pinned source picks the first eligible column tile width J that minimizes
tile count (`mul_mat_q_switch_J`). For Q8_0 and the Turing MMA path its J
candidates are 8, 16, 24, 32, 40, 48, 64, 80, 96, 112 and 128, filtered
by opt-in shared memory. The two column tiles of these cases have different
Stream-K reduction partitions: the flattened order is row tile, column tile
then K; partitions round down by chunks of 256 inputs. With the probe's
56-SM and 64-KiB assumptions, all three shapes use 32 tiles and 56 blocks.
Full 236 uses J=128. Suffix 150 uses J=80 (absolute boundary 166).
Suffix 172 uses J=96 (absolute boundary 160). The data support the changed
partition explanation; they do not prove numerical equivalence of a cache fix.
A preliminary host FP32 reconstruction did not reproduce exact GPU values.
It did not emulate the compiled `-use_fast_math` reciprocal precisely.

Direct follow-up: first verify SM/shared-memory properties and actual
dispatch on the same build. Observe tile size and Stream-K partition for the
first Q projection for prefix lengths 15/16/17 of the same 236-row input.
Predicted unusual intervals are [127,128), empty, [128,129). Then run a
diagnostic variant selecting one block per output tile for **both** full and
suffix Q8 MMQ, keeping the K loop order and input quantization fixed. A
persistent first-layer mismatch there is a counterexample to a partition-only
explanation. If it vanishes, check all later layers, MMQ/MMVQ dispatch at
short suffix lengths, and raw synthesis parity before timing any cache path.
Do not globally change Stream-K or turn caching on by default.

## QKV dispatch and follow-up

Talker and Predictor each have three different projection weights and reuse
one normalized activation. In the pinned Q8_0/F32 single-column case, CUDA
`ggml_cuda_mul_mat` selects MMVQ for ordinary contiguous resident weights.
MMVQ quantizes each activation using `quantize_row_q8_1_cuda` independently
per operation. Current fusion handles compatible matmul/bias and SwiGLU
patterns, not three Q/K/V consumers. The conclusion is source-level; mixed
weight types, compute-buffer views, multiple columns and non-CUDA backends
can select different paths. Measure the actual launch sequence with CUDA
graphs ON and OFF.

The local pinned Base and RU-stress metadata agree on every layer: 28 Talker
Q8_0 triples with K=2048 and 5 Predictor Q8_0 triples with K=1024. The Q/K/V
output widths are 2048/1024/1024 for both. With 14 single-column
Predictor passes and one single-column Talker decode, the eligible upper
bound is 2 × (28 + 14 × 5) = 196 redundant Q8_1 preparations per audio
frame. Including the two-column initial Predictor pass would give 206 only
if that path were also explicitly qualified. These are counts, not time saved.

The November Nsight probe on CMP rejected CUDA tracing (`ERR_NVCMPGPU`).
Its 82 host NVTX events cannot confirm kernel counts. Start with a
bounded host dispatch observer on the current sm75 build that records
weight type, matrix shape, chosen route and the quantization-launch site.
Collect once with capture OFF and separately through graph capture/replay;
observer logging must be disabled for the timed pairs.

Prefer an explicit same-type Q/K/V group at the backend boundary over
memoizing an input pointer. The allocator reuses addresses, values change
each replay, and CUDA-graph stream dependencies matter. A weight-row
concatenation probe is a separate alternative: preserve each weight row's
bytes, use disjoint output views, and compare every projection including
unequal GQA row widths, positive batch widths, and the final PCM. Do not
assume the new stride/output geometry keeps MMVQ/MMQ reductions unchanged.

The optional `qkv-pack-probe` reads one GGUF group at a time and compares
separate projections to byte-packed weights with disjoint output views.
CPU equality was exact for all 33 groups of each pinned Base and RU-stress
GGUF, at 1, 2, 8 and 9 columns (792 projection comparisons). One column
requires no output copy. With multiple columns the probe materializes
strided slices for readback; an engine path must propagate those strides
or account for copies. This is projection-level evidence with deterministic
synthetic activations, not a model trajectory or runtime speed comparison.

```powershell
cmake --build .build/cpu --target qkv-pack-probe
.build/cpu/qkv-pack-probe.exe <talker.gguf>
```

On an explicitly approved CUDA device, build this target in the CUDA
configuration and pass the backend name after the GGUF path. Keep this
isolated experiment distinct from MTP lookup. No packed QKV path in the
engine, narrow Top-K, or alternate precision is enabled by this PR.
