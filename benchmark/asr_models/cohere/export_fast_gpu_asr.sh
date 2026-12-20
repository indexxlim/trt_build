#!/usr/bin/env bash
# Cohere Transcribe 2.0 / 2.0 Nano -> fast-gpu-asr TensorRT 번들 (conda env fast_gpu_asr).
# A100(SM80)은 FP8이 없어 --fp8 없이 bf16. 옵션은 fast-gpu-asr README의 2.0 예시(--optimization-level 3)를 따르고
# batch만 지연용(bs 1)과 처리량용(bs 64, 디코더도 64)으로 나눴다.
#   CUDA_VISIBLE_DEVICES=1 bash benchmark/asr_models/cohere/export_fast_gpu_asr.sh
set -euo pipefail
OUT=/raid/checkpoint/trt_build/asr_engines
for model in ${MODELS:-cohere-transcribe-2.0 cohere-transcribe-2.0-nano}; do
  for bs in ${BATCHES:-1 64}; do
    fast-gpu-asr-export-cohere --model-id "CohereLabs/$model" \
      --output-dir "$OUT/$model/fast_gpu_asr-bf16-bs$bs" --batch-size "$bs" --decoder-batch-size "$bs" \
      --precision bf16 --optimization-level 3
  done
done
