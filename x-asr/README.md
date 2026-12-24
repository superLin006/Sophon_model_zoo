# X-ASR Offline (No-Punct) BM1684X Deployment

BM1684X deployment of `sherpa-onnx-x-asr-zipformer-transducer-zh-en-2026-06-03` (offline Zipformer2 transducer, **no punctuation**, 5,000-token zh/en SentencePiece vocabulary).

## Directory Layout

```text
x-asr/
├── configs/tokens.txt                  # Tracked runtime vocabulary (5000 tokens)
├── requirements.txt                    # CPU ONNX rewrite/validation dependencies
├── python/
│   ├── prepare_encoder_onnx.py         # Static-If inline + const-x Where + finite Softplus rewrite + ORT check
│   └── gen_bmodels.sh                  # TPU-MLIR v1.28.1 BF16/F16 conversion script
├── cpp/
│   ├── CMakeLists.txt
│   ├── build.sh                        # Cross-build via sophon-cross-build
│   └── src/{main,x_asr_frontend,x_asr_engine}.{h,cpp}
├── assets/                             # Ignored: downloaded tar/ONNX/test_wavs
├── models/BM1684X/                     # Ignored: compiled bmodels
└── deliver_x_asr_bm1684x_bf16.tar.gz   # Ignored: converted bmodel + CLI bundle for deployment
```

## Key Conversion Notes

1. **Static `If` inlining**: The upstream encoder contains 44 static shape-check `If` nodes. Choosing bucket length `T` with `(T - 7) % 2 == 0 && ((T - 7) // 2) % 8 == 0` (`263`, `519`, `1031`) allows inlining all taken branches with exact shape parity while keeping short `x_lens` padding masks dynamic.
2. **Constant-`x` `Where` rewrite**: Rewrites 57 scalar constant-`x` `Where(cond, c, y)` ops into `Cast + Sub + Mul (+ Add)` to avoid TPU-MLIR v1.28.1 `WhereBroadcast` duplicate-loc assertion (`Module.cpp:2078`).
3. **Finite Softplus rewrite (eliminates 95 `+inf` constants)**: Replaces all 95 unstable `out_proj` Swoosh Softplus patterns `Where(Equal(Cast(Log(Add(Exp(z), 1))), +inf), z, ...)` with the universally finite form `Relu(z) + Log(1 + Exp(-Abs(z)))` and prunes dead nodes (`remaining_inf = 0`, ORT `max_abs_diff = 1.19e-05`). Verified **`nan=0` across all 31 tested WAVs** (0 skipped frames).
4. **BF16 encoder precision**: Encoders compile with `--quantize BF16 --disable_layer_group` (2-byte weights, full FP32 exponent range); `decoder` and `joiner` remain `F16`.
5. **Dynamic bucket CLI**: `x_asr_cli` auto-discovers available `x_asr_encoder_{263,519,1031}_bf16.bmodel` files in `--model-dir`, or accepts explicit `--buckets 1031` for single-model deployment. Also includes a defensive `!std::isfinite` frame guard.

## Conversion & Build

```bash
# Inside sophon-tpumlir-v128 (/workspace -> Sophon_model_zoo)
bash x-asr/python/gen_bmodels.sh
# Or build a single 10s bucket:
BUCKETS="1031" BUILD_DEC_JOIN=0 bash x-asr/python/gen_bmodels.sh

# Cross-compile standalone BMRuntime CLI (aarch64)
bash x-asr/cpp/build.sh
```

## Model Inventory & BM1684X Measurements

| File | File Size | Device Mem | Input / Output |
|---|---|---|---|
| `x_asr_encoder_263_bf16.bmodel` | 292 MB | 294.3 MB | `[1,263,80] f32, [1] i32 → [1,64,512] f32, [1] f32` (~2.33s audio) |
| `x_asr_encoder_519_bf16.bmodel` | 297 MB | 306.9 MB | `[1,519,80] f32, [1] i32 → [1,128,512] f32, [1] f32` (~4.89s audio) |
| `x_asr_encoder_1031_bf16.bmodel` | 311 MB | 341.7 MB | `[1,1031,80] f32, [1] i32 → [1,256,512] f32, [1] f32` (~10.01s audio) |
| `x_asr_decoder_f16.bmodel` | 11 MB | 5.5 MB | `[1,2] i32 → [1,512] f32` |
| `x_asr_joiner_f16.bmodel` | 9.9 MB | 4.9 MB | `[1,512] f32, [1,512] f32 → [1,5000] f32` |

| Mode | Total NPU Mem | Load Time | 21-Eval Exact | Avg Latency | P50 / P95 | Avg RTF |
|---|---|---|---|---|---|---|
| 3-bucket (`263,519,1031`) | ~953.4 MB | 1.71 s | **21/21** (`nan=0`) | **56.5 ms** | 53.0 / 71.1 ms | **0.0257** |
| Single-bucket (`1031` only) | ~352.2 MB | 0.72 s | **21/21** (`nan=0`) | **100.0 ms** | 101.2 / 105.6 ms | **0.0461** |

- 6.8–8.2 s real Chinese meeting/interview WAVs (`bucket=1031`): `enc=68ms`, `total=161–179ms`, `RTF=0.0217–0.0237`, `nan=0`.
- `test_wavs/0.wav` (10.05 s zh/en mixed): `198.6ms`, `RTF=0.0198`, `nan=0`.

## Usage

```bash
# Multi-bucket auto-select (fastest for short commands):
./x_asr_cli --model-dir models --tokens tokens.txt --list wavs.list

# Single 10s bucket (lowest NPU memory):
./x_asr_cli --model-dir models --tokens tokens.txt --buckets 1031 --list wavs.list
```

## Delivery Bundle

The slimmed **single ~10s (`1031`) deployment archive** is packaged locally as `deliver_x_asr_bm1684x_bf16.tar.gz` (~241 MB, SHA-256 `e0317343f1988fc2c027886d4d240e3b80c610ae59e8d1b6b0cab287cbb22a06`, ignored by Git):

- `x_asr_encoder_1031_bf16.bmodel`
- `x_asr_decoder_f16.bmodel`
- `x_asr_joiner_f16.bmodel`
- `tokens.txt`
- `x_asr_cli` (aarch64 BMRuntime binary)
- `README_DELIVER.txt`
