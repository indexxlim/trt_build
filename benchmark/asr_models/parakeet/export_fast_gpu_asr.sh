#!/usr/bin/env bash
# Parakeet TDT 0.6B v3 -> fast-gpu-asr TensorRT 번들 (conda env fast_gpu_asr).
# batch 크기는 export 때 고정되므로 지연용(bs 1)과 처리량용(bs 64) 두 개를 만든다.
# 디코딩은 NeMo 기본값과 같은 TDT greedy (transducer_greedy_search, beam 1).
#   CUDA_VISIBLE_DEVICES=1 bash benchmark/asr_models/parakeet/export_fast_gpu_asr.sh
set -euo pipefail
NEMO=/raid/checkpoint/trt_build/asr_ckpt/parakeet/parakeet-tdt-0.6b-v3.nemo
OUT=/raid/checkpoint/trt_build/asr_engines/parakeet-tdt-0.6b-v3
# .nemo의 model_config.yaml은 토큰 목록(8192개) 때문에 OmegaConf 기본 YAML 확장 한도(10000)를 넘는다
export OMEGACONF_MAX_YAML_EXPANDED_NODES=${OMEGACONF_MAX_YAML_EXPANDED_NODES:-1000000}
PREC=${PREC:-bf16}
for bs in ${BATCHES:-1 64}; do
  fast-gpu-asr-export-parakeet --model-path "$NEMO" --output-dir "$OUT/fast_gpu_asr-$PREC-bs$bs" \
    --batch-size "$bs" --decoder-type transducer_greedy_search --beam 1 \
    --encoder-precision "$PREC" --decoder-precision "$PREC" \
    --min-audio-seconds 0.1 --opt-audio-seconds 8 --max-audio-seconds 40 --optimization-level 5
done
