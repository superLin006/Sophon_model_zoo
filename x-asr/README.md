# X-ASR Offline (No-Punct) BM1684X Deployment

BM1684X deployment of `sherpa-onnx-x-asr-zipformer-transducer-zh-en-2026-06-03` (offline Zipformer2 transducer, **no punctuation**, 5,000-token zh/en SentencePiece vocabulary).

## Directory Layout

```text
x-asr/
├── configs/tokens.txt                  # Tracked runtime vocabulary (5000 tokens)
├── requirements.txt                    # CPU ONNX rewrite/validation dependencies
├── python/
│   ├── prepare_encoder_onnx.py         # Static-If inline + const-x Where + finite Softplus rewrite + ORT check
│   ├── gen_w8bf16_qtable.py            # Generates quantize_table keeping small/unaligned MatMuls (K/N<64) in BF16
│   └── gen_bmodels.sh                  # TPU-MLIR v1.28.1 W8BF16 (default) / BF16 conversion script
├── cpp/
│   ├── CMakeLists.txt
│   ├── build.sh                        # Cross-build libx_asr.so + x_asr_cli + sdk_example
│   ├── src/{main,x_asr_frontend,x_asr_engine,context_graph}.{h,cpp}
│   ├── examples/sdk_example.cpp        # C++ SDK runtime hotword demo
│   └── tests/test_context_graph.cpp    # Host-only Aho-Corasick unit test
├── assets/                             # Ignored: downloaded tar/ONNX/test_wavs
├── models/BM1684X/                     # Ignored: compiled bmodels
└── deliver_x_asr_bm1684x_w8bf16.tar.gz # Ignored: all-in-one out-of-the-box BM1684X bundle (WS + SDK + CLI)
```

## Key Conversion Notes

1. **Static `If` inlining**: The upstream encoder contains 44 static shape-check `If` nodes. Choosing bucket length `T` with `(T - 7) % 2 == 0 && ((T - 7) // 2) % 8 == 0` (`263`, `519`, `1031`) allows inlining all taken branches with exact shape parity while keeping short `x_lens` padding masks dynamic.
2. **Constant-`x` `Where` rewrite**: Rewrites 57 scalar constant-`x` `Where(cond, c, y)` ops into `Cast + Sub + Mul (+ Add)` to avoid TPU-MLIR v1.28.1 `WhereBroadcast` duplicate-loc assertion (`Module.cpp:2078`).
3. **Finite Softplus rewrite (eliminates 95 `+inf` constants)**: Replaces all 95 unstable `out_proj` Swoosh Softplus patterns `Where(Equal(Cast(Log(Add(Exp(z), 1))), +inf), z, ...)` with the universally finite form `Relu(z) + Log(1 + Exp(-Abs(z)))` and prunes dead nodes (`remaining_inf = 0`, ORT `max_abs_diff = 1.19e-05`). Verified **`nan=0` across all 31 tested WAVs** (0 skipped frames).
4. **Mixed-precision `W8BF16 (g64)` default (BF16 optional)**: 87 small/unaligned `A16MatMul` ops (`K<64` or `N<64`, such as `out_proj`/`in_proj` slices) hit `A16MatMul.cpp:274 invalid scale channel` in TPU-MLIR v1.28.1. `gen_w8bf16_qtable.py` keeps those 87 ops in `BF16` and quantizes the remaining 352 backbone `MatMul` ops to `W8BF16 (g64)` — cutting encoder file size by **41.9%** and DevMem by **38.3%** with zero degradation on 25-WAV eval and **0.25% CER** vs BF16 on 100 real-world clips. `decoder` and `joiner` remain `F16`.
5. **Dynamic bucket CLI**: `x_asr_cli` auto-discovers available `x_asr_encoder_{263,519,1031}_w8bf16.bmodel` (falling back to `_bf16.bmodel`) in `--model-dir`, or accepts explicit `--buckets 1031` for single-model deployment. Also includes a defensive `!std::isfinite` frame guard.

## Conversion & Build

```bash
# Inside sophon-tpumlir-v128 (/workspace -> Sophon_model_zoo)
bash x-asr/python/gen_bmodels.sh                  # default: W8BF16 (g64)
# Build a single 10s W8BF16 bucket:
BUCKETS="1031" BUILD_DEC_JOIN=0 bash x-asr/python/gen_bmodels.sh
# Or build legacy BF16 baseline:
QUANT=BF16 BUCKETS="1031" bash x-asr/python/gen_bmodels.sh

# Cross-compile standalone BMRuntime CLI (aarch64)
bash x-asr/cpp/build.sh
```

## Model Inventory & BM1684X Measurements

| File | File Size | Device Mem | Input / Output |
|---|---|---|---|
| `x_asr_encoder_1031_w8bf16.bmodel` (delivery default) | **180.8 MiB** | **210.8 MiB** | `[1,1031,80] f32, [1] i32 → [1,256,512] f32, [1] f32` (~10.01s audio) |
| `x_asr_encoder_1031_bf16.bmodel` (baseline) | 311.0 MiB | 341.7 MiB | same |
| `x_asr_encoder_263_bf16.bmodel` | 292 MiB | 294.3 MiB | `[1,263,80] f32, [1] i32 → [1,64,512] f32, [1] f32` (~2.33s audio) |
| `x_asr_encoder_519_bf16.bmodel` | 297 MiB | 306.9 MiB | `[1,519,80] f32, [1] i32 → [1,128,512] f32, [1] f32` (~4.89s audio) |
| `x_asr_decoder_f16.bmodel` | 11 MiB | 5.5 MiB | `[1,2] i32 → [1,512] f32` |
| `x_asr_joiner_f16.bmodel` | 9.9 MiB | 4.9 MiB | `[1,512] f32, [1,512] f32 → [1,5000] f32` |

### Quantization A/B on BM1684X (`T=1031`, `g64`, 87 small ops kept BF16/F16)

| Mode | Encoder File | DevMem | Load | 25-WAV Exact | 100-Clip Exact | 100-Clip CER vs BF16 | `itc_505` (20) CER vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16` (baseline) | 311.0 MiB | 341.7 MiB | 727.6 ms | 25/25 | 100/100 | 0.00% | 0.00% |
| **`W8BF16` (selected)** | **180.8 MiB** | **210.8 MiB** | **520.4 ms** | **25/25** | **95/100** | **0.25%** | **1.13%** |
| `W4BF16` | 112.2 MiB | 142.2 MiB | 406.6 ms | 24/25 | 68/100 | 2.44% | 5.83% |
| `W4F16` | 112.2 MiB | 142.2 MiB | 401.0 ms | 24/25 | 70/100 | 2.54% | 6.16% |

- `W8BF16` delivers **95/100** exact match on real-world meeting/interview/far-field audio (`zh_meeting` 59/60 CER 0.07%, `en_interview` 20/20 CER 0.00%, `itc_505` 16/20 CER 1.13%), while `W4*` degrades on far-field `itc_505` (5.8%–6.2% CER) for only ~1 ms extra speed.
- `test_wavs/0.wav` (10.05 s zh/en mixed, `W8BF16`): `enc=66.4ms`, `total=196.8ms`, `RTF=0.0196`, `nan=0`.

## Usage (CLI & C++ SDK + Hotwords)

- **Default (`decoding_method="auto"`, no hotwords)**: uses Greedy Search with zero extra overhead.
- **Hotwords enabled (`--hotwords` / `--hotwords-file` or `SetHotwords()`)**: automatically switches to `modified_beam_search` with an Aho-Corasick `ContextGraph` (no `.bmodel` retraining or reconversion required; runtime hotword updates need no model reload).

```bash
# Single 10s W8BF16 bucket (auto-discovered, greedy):
./x_asr_cli --model-dir models --tokens tokens.txt input.wav

# Enable hotwords (inline or file, optional :score per phrase):
./x_asr_cli --model-dir models --tokens tokens.txt \
  --hotwords "一般现在时:2.5,李海腾:2.5" --beam-size 4 input.wav
./x_asr_cli --model-dir models --tokens tokens.txt \
  --hotwords-file hotwords.txt --hotwords-score 1.5 --beam-size 4 --list wavs.list

# C++ SDK demo (links lib/libx_asr.so):
./examples/sdk_example models tokens.txt input.wav "一般现在时 :2.5"
```

### Hotword Verification on BM1684X (`W8BF16`, `beam_size=4`, `decoder`/`joiner` batch=1)

| Clip | Greedy (no hotwords) | Hotwords (`ContextGraph` + beam 4) | Result |
|---|---|---|---|
| `0.wav` (10.05s bilingual, unrelated) | 197.9 ms / RTF 0.0197 | 610.5 ms / RTF 0.0607 | **Exact match (zero false trigger)** |
| `3.wav` (8.83s, hotword `一般现在时:2.5`) | 183.0 ms (`一般现代时`) | 548.5 ms / RTF 0.0621 (`一般现在时`) | **Corrected** |
| `li_haiteng.wav` (4.74s real meeting, `李海腾:2.5`) | 132.9 ms (`林海腾`) | 339.4 ms / RTF 0.0716 (`李海腾`) | **Corrected** |

## Delivery Bundle (Out-of-the-Box All-in-One)

The finalized **single ~10s (`1031`) `W8BF16` all-in-one BM1684X archive** is packaged locally as `deliver_x_asr_bm1684x_w8bf16.tar.gz` (**174 MB / 181,874,372 bytes**, SHA-256 `a287d16ab9559a488159c4c9c3c386e46861987104f8663753dc7abd32ad300b`, ignored by Git). Verified out-of-the-box on BM1684X with `unset LD_LIBRARY_PATH`:

- `start_ws_server.sh` + `asr-server` (prebuilt from `itc_ai/sherpa-onnx` `itc` @ `91881f7e`: real-time WebSocket + Silero VAD + forced-greedy `2pass-online` + 3-way hotwords)
- `lib/{libsherpa-onnx-c-api.so,libsherpa-onnx-cxx-api.so,libonnxruntime.so,libx_asr.so}` + `include/{sherpa-onnx/c-api/,x-asr/}`
- `models/x-asr/{x_asr_encoder_1031_w8bf16,x_asr_decoder_f16,x_asr_joiner_f16}.bmodel`, `tokens.txt`, `hotwords.txt.example`
- `models/vad/silero_vad.onnx`
- `x_asr_cli` (aarch64 CLI, rpath auto-loads `lib/libx_asr.so`)
- `examples/{test_ws_client.py,x_asr_sophon.json,sdk_example.cpp,sdk_example}`
- `test_wavs/{0.wav,3.wav}`, `README.md`

BM1684X 1× real-time WebSocket streaming verification (`100 ms` PCM chunks, system memory **`391 MB / 5106 MB (7%)`**):

- No hotwords (`2pass-online` enabled): `0.wav` 7 partials + 5 VAD finals (`78.1–92.2 ms`), `3.wav` 6 partials + final (`114.8 ms`, RTF `0.0332`).
- Dynamic JSON hotwords (`["一般现在时 :2.5", "李海腾 :2.5"]`, `2pass-online` forced Greedy): `3.wav` corrected `一般现代时 → 一般现在时` (`267.3 ms`, RTF `0.0773`); `li_haiteng.wav` (4.74s real meeting) matched `李海腾` (`344.4 ms`, RTF `0.0708`); `0.wav` zero false triggers (`117.3–173.8 ms`).
- Static `--hotwords_file` verified identically (`267.1 ms` / `344.7 ms`).
