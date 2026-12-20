#!/usr/bin/env bash
# Parakeet TDT / Cohere Transcribe 전 백엔드 측정 (엔진은 parakeet/, cohere/ 의 export_fast_gpu_asr.sh로 미리 만든다).
# + Whisper 처리량. 결과: benchmark/results/<model>/*.json, results/<whisper>/throughput/, 표: python benchmark/asr_models/compare.py
#   GPU=1 bash benchmark/asr_models/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source ~/anaconda3/etc/profile.d/conda.sh
export CUDA_VISIBLE_DEVICES=${GPU:-0}
B=benchmark/asr_models

conda activate nemo
python $B/parakeet/bench_nemo.py --precision fp32 --write-reference   # 기준 출력
python $B/parakeet/bench_nemo.py --precision bf16
conda activate cohere_asr
python $B/parakeet/bench_hf.py --precision bf16
for m in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
  python $B/cohere/bench_hf.py --model $m --write-reference           # 기준 출력
done
conda activate fast_gpu_asr
python $B/parakeet/bench_fast_gpu_asr.py
for m in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
  python $B/cohere/bench_fast_gpu_asr.py --model $m
done
# Whisper 처리량 (같은 오디오·같은 batch). TRT-LLM은 MAX_BATCH=64 엔진 필요 (benchmark/trtllm/build.sh)
for v in large-v3 large-v3-turbo; do
  conda activate cohere_asr; WHISPER_VARIANT=$v python $B/whisper_throughput.py --backend hf
  conda activate ct2;        WHISPER_VARIANT=$v python $B/whisper_throughput.py --backend ct2
  conda activate trtllm;     WHISPER_VARIANT=$v python $B/whisper_throughput.py --backend trtllm
done
python3 $B/compare.py | tee benchmark/results/ASR_MODELS.md
