# Parakeet TDT / Cohere Transcribe 벤치

Whisper 외에 지금 상위권인 오픈 ASR 모델 두 개를 Whisper 표와 같은 오디오, 같은 GPU(A100 80GB)에서 잰다.

| 모델 | 크기 | 언어 | 백엔드 |
|---|---|---|---|
| [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | 0.6B | 유럽 25개 (한국어 없음) | NeMo fp32 / bf16, HF transformers bf16, fast-gpu-asr bf16 |
| [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B | 14개 (한국어 포함) | HF transformers bf16, fast-gpu-asr bf16 |
| [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M | 14개 | HF transformers bf16, fast-gpu-asr bf16 |

정확도는 직접 재지 않고 공개 수치를 인용한다: [published_accuracy.json](published_accuracy.json)
(Open ASR Leaderboard v1.19.1 영어 9개 세트 평균 WER, Cohere 모델 카드의 FLEURS 한국어 CER).
리더보드 RTFx는 제출자 장비(주로 H200) 값이라 여기 A100 측정과 섞지 않는다.

결과 표: [../results/ASR_MODELS.md](../results/ASR_MODELS.md) (모델별 표, Whisper 처리량, 종합 Top-5)

## 측정 방법

- **지연**: batch 1. `data/audio.npz`의 EN 5.9초(LibriSpeech dummy), KO 30초(뉴스) = Whisper 표와 같은 오디오.
  warmup 2회 뒤 10회 wall-clock p50/p99. 전처리(특징 추출)부터 텍스트까지 포함.
- **처리량**: `data/throughput_audio.npz` = LibriSpeech test-clean 앞 512개(1.14시간, 평균 8초)를 원래 순서대로
  batch 64씩. 앞 2 batch로 warmup한 뒤 한 번 끝까지. RTFx = 오디오 길이 / 처리 시간.
- **출력 확인**: 모델별 기준 백엔드(Parakeet = NeMo fp32, Cohere = HF transformers)가 `data/<model>/reference.json`을 쓰고
  나머지 백엔드는 그 텍스트와 비교한다(`match_ref`, `cer_vs_ref`).
- 결과 json의 `other_processes`가 비어 있어야 빈 GPU에서 잰 값이다.
- fast-gpu-asr는 batch 크기가 export 때 고정이라 bs1(지연), bs64(처리량) 엔진을 따로 만든다.
- Whisper 처리량은 [whisper_throughput.py](whisper_throughput.py) (HF / CTranslate2 / TensorRT-LLM, batch 64).
  Whisper 지연은 기존 `benchmark/*/bench.py` 결과를 쓴다.

## 실행

```bash
# 0. 오디오 (py311 env: datasets, av)
python benchmark/prepare_audio.py

# 1. 체크포인트·엔진 (/raid/checkpoint/trt_build/asr_ckpt, asr_engines)
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('nvidia/parakeet-tdt-0.6b-v3', 'parakeet-tdt-0.6b-v3.nemo', local_dir='/raid/checkpoint/trt_build/asr_ckpt/parakeet')"
conda activate fast_gpu_asr
CUDA_VISIBLE_DEVICES=0 bash benchmark/asr_models/parakeet/export_fast_gpu_asr.sh
CUDA_VISIBLE_DEVICES=0 bash benchmark/asr_models/cohere/export_fast_gpu_asr.sh
conda activate trtllm
MAX_BATCH=64 bash benchmark/trtllm/build.sh; MAX_BATCH=64 WHISPER_VARIANT=large-v3-turbo bash benchmark/trtllm/build.sh

# 2. 전체 측정 + 표
GPU=0 bash benchmark/asr_models/run_all.sh
# 빈 GPU가 생기면 알아서 시작 (Whisper 지연 run_all.sh까지 이어서)
bash benchmark/run_when_idle.sh
```

## 파일

| 파일 | 내용 |
|---|---|
| `common_asr.py` | 오디오 로드, 지연·처리량 측정, 결과 저장 |
| `parakeet/bench_nemo.py`, `bench_hf.py`, `bench_fast_gpu_asr.py`, `export_fast_gpu_asr.sh` | Parakeet 백엔드별 |
| `cohere/bench_hf.py`, `bench_fast_gpu_asr.py`, `export_fast_gpu_asr.sh` | Cohere 2.0 / Nano (`--model`) |
| `whisper_throughput.py` | Whisper large-v3 / turbo 처리량 |
| `compare.py` | 모델별 표 + Whisper 처리량 + 종합 Top-5 |
| `published_accuracy.json` | 인용한 정확도와 출처 |
| `requirements.txt` | env `cohere_asr`, 그리고 각 백엔드가 쓰는 env 정리 |

## 환경

| env | 용도 | 비고 |
|---|---|---|
| `nemo` | Parakeet NeMo | nemo_toolkit 2.6.0, torch 2.9.1. typing_extensions가 빠져 있어 `pip install "typing_extensions~=4.14.0"` |
| `cohere_asr` | HF transformers (Cohere, Parakeet, Whisper 처리량) | Python 3.11, transformers 5.27.1, torch 2.15.0+cu132 ([requirements.txt](requirements.txt)) |
| `fast_gpu_asr` | fast-gpu-asr 0.3.0 | [../fast_gpu_asr/requirements.txt](../fast_gpu_asr/requirements.txt) |
| `ct2`, `trtllm` | Whisper 처리량 | 기존 env |

주의할 점:

- Parakeet `.nemo`의 model_config.yaml은 토큰 목록(8192개) 때문에 OmegaConf 기본 YAML 확장 한도(10000)를 넘는다.
  `OMEGACONF_MAX_YAML_EXPANDED_NODES`를 올린다 (export 스크립트와 bench에 넣어 둠).
- A100(SM80)은 FP8이 없어 Cohere fast-gpu-asr는 bf16이다. H100 이상이면 `--fp8`로 더 빠르다.
- vLLM: Cohere 2.0은 전용 Docker 이미지(`vllm/vllm-openai:cohere-asr-v2`)로만 지원돼서, 루트 디스크 여유(61GB)를 고려해 하지 않았다.
