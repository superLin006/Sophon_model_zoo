#!/usr/bin/env bash
set -euo pipefail

# Run inside TPU-MLIR v1.28.1 container where /workspace points to Sophon_model_zoo root.
# Usage:
#   bash x-asr/python/gen_bmodels.sh            # builds all: encoder 263/519/1031 (BF16), decoder (F16), joiner (F16)
#   BUCKETS="1031" bash x-asr/python/gen_bmodels.sh

ASSET_DIR=${ASSET_DIR:-/workspace/x-asr/assets/sherpa-onnx-x-asr-zipformer-transducer-zh-en-2026-06-03}
OUT_DIR=${OUT_DIR:-/workspace/x-asr/models/BM1684X}
PREP_PY=/workspace/x-asr/python/prepare_encoder_onnx.py
BUCKETS=${BUCKETS:-"263 519 1031"}
BUILD_DEC_JOIN=${BUILD_DEC_JOIN:-1}

mkdir -p "$OUT_DIR"

if [ "$BUILD_DEC_JOIN" = "1" ]; then
  WORK=$(mktemp -d /tmp/xasr-dj-XXXXXX)
  trap 'rm -rf "$WORK"' EXIT
  cd "$WORK"

  echo "=== Building decoder F16 ==="
  model_transform.py --model_name x_asr_decoder \
    --model_def "$ASSET_DIR/decoder-epoch-99-avg-1.onnx" \
    --input_shapes "[[1,2]]" \
    --input_types "int32" \
    --output_names "decoder_out" \
    --mlir dec.mlir
  model_deploy.py --mlir dec.mlir \
    --quantize F16 \
    --chip bm1684x \
    --disable_layer_group \
    --model "$OUT_DIR/x_asr_decoder_f16.bmodel"

  echo "=== Building joiner F16 ==="
  model_transform.py --model_name x_asr_joiner \
    --model_def "$ASSET_DIR/joiner-epoch-99-avg-1.onnx" \
    --input_shapes "[[1,512],[1,512]]" \
    --input_types "float32,float32" \
    --output_names "logit" \
    --mlir join.mlir
  model_deploy.py --mlir join.mlir \
    --quantize F16 \
    --chip bm1684x \
    --model "$OUT_DIR/x_asr_joiner_f16.bmodel"

  rm -rf "$WORK"
  trap - EXIT
fi

for T in $BUCKETS; do
  WORK=$(mktemp -d "/tmp/xasr-enc-${T}-XXXXXX")
  trap 'rm -rf "$WORK"' EXIT
  cd "$WORK"

  echo "=== [T=${T}] Preparing static encoder ONNX ==="
  python3 "$PREP_PY" "$ASSET_DIR/encoder-epoch-99-avg-1.onnx" "enc_${T}.onnx" "$T"

  echo "=== [T=${T}] model_transform.py ==="
  model_transform.py --model_name "x_asr_encoder_${T}" \
    --model_def "enc_${T}.onnx" \
    --input_shapes "[[1,${T},80],[1]]" \
    --input_types "float32,int32" \
    --output_names "encoder_out,encoder_out_lens" \
    --mlir "enc_${T}.mlir"

  echo "=== [T=${T}] model_deploy.py BF16 ==="
  model_deploy.py --mlir "enc_${T}.mlir" \
    --quantize BF16 \
    --chip bm1684x \
    --disable_layer_group \
    --model "$OUT_DIR/x_asr_encoder_${T}_bf16.bmodel"

  rm -rf "$WORK"
  trap - EXIT
  echo "=== [T=${T}] DONE ==="
done

ls -lh "$OUT_DIR"/*.bmodel
