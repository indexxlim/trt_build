# Whisper large-v3 / large-v3-turbo 추론 백엔드 비교

> large-v2 기준 결과와 프로파일 기반 원인 분석(2026-10)은 [README_v2.md](README_v2.md)에 있다.

## 목적

`notebooks/whisper.ipynb`의 TensorRT(NNDF) 경로가 HF 대비 2.3배 정도에서 멈춘 이유를 확인하고, 다음 두 가지를 같은 조건에서 수치로 비교한다.

1. 레거시 TensorRT 경로(NNDF, `torch.compile(backend="torch_tensorrt")`)를 어디까지 끌어올릴 수 있는가
2. 현행 백엔드(CTranslate2, TensorRT-LLM)와 비교하면 어떤가

그리고 각 백엔드가 가장 빠른 백엔드보다 **왜**, **어디서(인코더 / 디코더 GPU / CPU 대기 / 커널 종류)** 느린지 프로파일로 설명한다.

## 실험

### 대상

| 폴더 | conda env | 백엔드 |
|---|---|---|
| [nndf_legacy/](nndf_legacy/README.md) | `trt86` (py3.8, TRT 8.6.1, torch 2.0.1, transformers 4.24) | HF transformers(기준선), `torch.compile(backend="torch_tensorrt")`(Torch-TensorRT 1.4.0), NNDF TensorRT non-KV(opset 12), NNDF 흐름 자체 구현 v1(KV cache, opset 17), v2(+정적 shape, GPU 루프, CUDA graph) |
| [ct2/](ct2/README.md) | `ct2` (py3.10) | CTranslate2 4.8.3 (FP16, INT8) |
| [trtllm/](trtllm/README.md) | `trtllm` (py3.12, TRT 10.14) | TensorRT-LLM 1.2.1 (FP16, INT8 weight-only) |
| [asr_models/](asr_models/README.md) | `nemo`, `cohere_asr`, `fast_gpu_asr` | Parakeet TDT v3, Cohere Transcribe 2.0 / Nano (NeMo, HF transformers, fast-gpu-asr), Whisper 처리량 |

### 조건

- 모델은 `openai/whisper-large-v3`(디코더 32층), `openai/whisper-large-v3-turbo`(디코더 4층)이다. `WHISPER_VARIANT`로 고른다. batch 1, greedy, 최대 448토큰.
- 입력은 `data/<variant>/inputs.npz`의 HF `WhisperProcessor` log-mel (1, 128, 3000)이고, 모든 백엔드가 같은 텐서를 쓴다. `prepare_inputs.py`로 만든다.
  - EN: librispeech dummy[0], 5.9초, 23토큰
  - KO: `notebooks/korean_news.mp4` 앞 30초, 124토큰
- 프롬프트는 `<|startoftranscript|><|lang|><|transcribe|><|notimestamps|>`이다.
- suppress 규칙(suppress_tokens 88개, begin_suppress)은 `generation_config.json`에서 읽어 모든 백엔드에 같이 건다(`common.apply_generation_rules`). TensorRT-LLM은 `bad_words_list`로 넣는다.
- 정확도는 HF transformers FP32 `generate` 결과(`data/<variant>/reference.json`, transformers 4.55.2로 생성)와 텍스트가 완전히 같은지, 그리고 CER로 본다.
- 시간은 warmup 2회 후 10회 반복한 wall-clock p50이다. 매 회 GPU를 sync하고, E2E는 인코더와 디코딩 전체를 포함한다.

### 방법

| 단계 | 내용 | 실행 |
|---|---|---|
| 속도와 정확도 | 백엔드별 `bench.py`. 결과는 `results/<variant>/*.json` | `GPU=0 bash benchmark/run_all.sh` → `results/<variant>/RESULTS.md` |
| 다른 모델과 처리량 | Parakeet / Cohere 지연·처리량, Whisper 처리량(batch 64) | `GPU=0 bash benchmark/asr_models/run_all.sh` → `results/ASR_MODELS.md` |
| 빈 GPU 대기 실행 | 다른 프로세스가 없는 GPU를 5분 확인한 뒤 위 두 개를 연달아 | `bash benchmark/run_when_idle.sh` |
| 프로파일링 | 한국어 E2E 1회를 nsys(TRT-LLM은 torch profiler)와 cProfile로 기록 | `WHISPER_VARIANT=large-v3 GPU=0 bash benchmark/profiling/run_profile.sh` → `python benchmark/profiling/analyze.py` → `profiling/<variant>/PROFILE.md` |
| 개별 실험 | LayerNorm FP16 overflow, Torch-TensorRT 미지원 op와 재컴파일, v1/v2 정확도 검증, v2 step 실측, 토큰당 비교 | [experiments/](experiments/) |

모든 실험의 목적, 조건, 결과, 버린 측정과 그 이유는 [EXPERIMENTS.md](EXPERIMENTS.md)에 시간순으로 기록했다.

## 결과 (빈 GPU, A100-SXM4-80GB)

E2E p50이다. 2026-12-18 03:54~04:24에 `run_when_idle.sh`로 빈 GPU 0을 받아 연달아 측정했다. 모든 결과 json의 `other_processes`(같은 GPU의 다른 프로세스)가 비어 있다.

### whisper-large-v3

| 구분 | 백엔드 | 정밀도 | 인코더 p50 (ms) | E2E EN p50 (ms) | E2E KO p50 (ms) | HF FP16 대비 (EN / KO) | 텍스트 == HF |
|---|---|---|---|---|---|---|---|
| 기준선 | HF transformers `generate` (KV cache) | FP16 | 47.6 | 575.1 | 2643.7 | 1.0x / 1.0x | ✅ |
| 레거시 | `torch.compile(encoder, backend="torch_tensorrt")` + HF decoder | FP16 | 200.7 | 739.4 | 2849.4 | 0.8x / 0.9x | ✅ |
| 레거시 | NNDF TensorRT (non-KV, opset 12) | FP16 | 41.8 | 245.9 | 1100.2 | 2.3x / 2.4x | ❌ EN 쉼표 1개 (CER 0.014) |
| 레거시 | NNDF 흐름 자체 구현 v1 (KV cache, opset 17) | FP16 | 17.9 | 207.6 | 1050.4 | 2.8x / 2.5x | ✅ |
| 레거시 | NNDF 흐름 자체 구현 v2 (+정적 shape, GPU 루프, CUDA graph) | FP16 | 17.7 | 156.6 | 654.6 | 3.7x / 4.0x | ✅ |
| 현행 | CTranslate2 4.8.3 | FP16 | 57.3 | 204.1 | 799.6 | 2.8x / 3.3x | ✅ |
| 현행 | CTranslate2 4.8.3 | INT8 + FP16 | 59.0 | 270.3 | 1109.0 | 2.1x / 2.4x | ✅ |
| 현행 | **TensorRT-LLM 1.2.1** (C++ runtime) | FP16 | - | **124.4** | 572.0 | **4.6x** / 4.6x | ✅ |
| 현행 | **TensorRT-LLM 1.2.1** (C++ runtime) | INT8 weight-only | - | **123.2** | **565.6** | **4.7x / 4.7x** | ✅ |

### whisper-large-v3-turbo

| 구분 | 백엔드 | 정밀도 | 인코더 p50 (ms) | E2E EN p50 (ms) | E2E KO p50 (ms) | HF FP16 대비 (EN / KO) | 텍스트 == HF |
|---|---|---|---|---|---|---|---|
| 기준선 | HF transformers `generate` (KV cache) | FP16 | 48.5 | 133.1 | 448.7 | 1.0x / 1.0x | ✅ |
| 레거시 | `torch.compile(encoder, backend="torch_tensorrt")` + HF decoder | FP16 | 202.1 | 280.3 | 589.0 | 0.5x / 0.8x | ✅ |
| 레거시 | NNDF TensorRT (non-KV, opset 12) | FP16 | 41.7 | 84.1 | 248.2 | 1.6x / 1.8x | ✅ |
| 레거시 | NNDF 흐름 자체 구현 v1 (KV cache, opset 17) | FP16 | 17.7 | 44.9 | 173.6 | 3.0x / 2.6x | ✅ |
| 레거시 | **NNDF 흐름 자체 구현 v2** (+정적 shape, GPU 루프, CUDA graph) | FP16 | **15.5** | **37.7** | **116.9** | **3.5x / 3.8x** | ✅ |
| 현행 | CTranslate2 4.8.3 | FP16 | 56.0 | 77.7 | 169.4 | 1.7x / 2.6x | ✅ |
| 현행 | CTranslate2 4.8.3 | INT8 + FP16 | 59.2 | 89.8 | 220.1 | 1.5x / 2.0x | ✅ |
| 현행 | TensorRT-LLM 1.2.1 (C++ runtime) | FP16 | - | 38.6 | 132.7 | 3.5x / 3.4x | ✅ |
| 현행 | TensorRT-LLM 1.2.1 (C++ runtime) | INT8 weight-only | - | 41.7 | 135.7 | 3.2x / 3.3x | ✅ |

- "NNDF 흐름 자체 구현"은 NNDF 노트북의 흐름(HF → ONNX → TRT 엔진 → greedy)과 환경(TensorRT 8.6, torch 2.0.1)을 따라 새로 작성한 [Whisper/trt_kv.py](../Whisper/trt_kv.py)다. 원래 NNDF의 KV cache 경로는 BART/T5 코드가 섞여 동작하지 않았다.
- TensorRT-LLM의 인코더는 C++ runtime이 디코더와 한 번에 실행해서 따로 잴 수 없다.
- NNDF non-KV v3 EN의 쉼표 차이는 그 토큰의 FP16 near-tie다(turbo와 KO는 일치).
- v2→v3에서 바뀐 점(128-mel, vocab 51866, suppress 규칙 위치, turbo max_length, 환경)과 대응은 [EXPERIMENTS.md](EXPERIMENTS.md) E15.

### 처리량 (batch 64)

LibriSpeech test-clean 512개(1.14시간, 평균 8초)를 batch 64로, 특징 추출 포함. RTFx = 오디오 길이 / 처리 시간.

| 모델 | HF transformers | CTranslate2 FP16 | TensorRT-LLM FP16 (batch 64 엔진) |
|---|---:|---:|---:|
| whisper-large-v3 | 156.5 | 91.5 | **199.0** |
| whisper-large-v3-turbo | **299.2** | 117.8 | 281.7 |

Whisper는 입력을 30초로 패딩하고 turbo도 인코더는 32층 그대로라 batch 처리량은 인코더에 묶이고, 백엔드 차이가 batch 1보다 훨씬 작다.

### 다른 모델: Parakeet TDT, Cohere Transcribe

같은 EN/KO 오디오와 같은 처리량 세트로 쟀다. 모델별 표, Whisper와 합친 정확도·속도 Top-5(정확도는 공개 수치 인용)는 [results/ASR_MODELS.md](results/ASR_MODELS.md), 방법은 [asr_models/README.md](asr_models/README.md).

| 모델 | 가장 빠른 백엔드 | E2E EN p50 (ms) | E2E KO p50 (ms) | RTFx (batch 64) | HF transformers 대비 |
|---|---|---:|---:|---:|---|
| parakeet-tdt-0.6b-v3 | fast-gpu-asr BF16 | 9.5 | 한국어 미지원 | 1,958.1 | 지연 10.8배, 처리량 5.4배 |
| cohere-transcribe-2.0 | fast-gpu-asr BF16 | 34.4 | 174.2 | 781.7 | 지연 10.7 / 11.3배, 처리량 4.4배 |
| cohere-transcribe-2.0-nano | fast-gpu-asr BF16 | 17.0 | 89.2 | 2,085.2 | 지연 14.0 / 16.7배, 처리량 7.1배 |

## 원인 분석: TensorRT-LLM FP16과 왜 차이 나는가

한국어 샘플 E2E 1회를 nsys(TRT-LLM은 torch profiler)와 cProfile로 기록해 인코더 / 디코더 GPU / 디코더 대기(GPU가 CPU를 기다린 시간)로 나눴다(12-21, 빈 GPU). 커널 단위 근거와 표 전체는 [profiling/README.md](profiling/README.md).

| 백엔드 | large-v3 ΔE2E | 주원인 | turbo ΔE2E | 주원인 |
|---|---|---|---|---|
| 자체 구현 v2 | +83ms | **attention**: self-attention이 정적 448칸 전체를 매 step 계산(20us 고정), cross-attention `mha_v1`이 블록 20개로 48us. TRT-LLM `mmha`는 평균 17us. 행렬곱(FP16 `gemvx`)과 CPU 대기(0)는 v2가 낫다 | **−16ms** | 디코더 4층이라 토큰당 GPU가 짧아서 TRT-LLM의 step당 CPU 대기(0.23ms)와 샘플링 등 작은 커널(0.20ms)이 더 크다. v2는 CUDA graph + GPU 루프라 둘 다 거의 없다 |
| CTranslate2 FP16 | +228ms | elementwise, LayerNorm, softmax가 따로 도는 커널(904개/토큰) + launch 대기 + 인코더 62ms | +37ms | 인코더 54ms (디코더 GPU는 가장 짧음) |
| 자체 구현 v1 | +478ms | 동적 shape: 32x32 tensor GEMM, 긴 query용 `mha_v2`, step마다 enqueue와 `.item()` 동기화 | +41ms | 같음 |
| NNDF non-KV | +528ms | KV cache 없이 매 step 전체 재계산 | +116ms | 같음 |
| HF transformers | +2072ms | Python op dispatch: GPU가 72% 시간 동안 CPU를 기다림 | +316ms | 같음 (70%) |
| `torch_tensorrt` 인코더 | +2277ms | HF와 같은 대기 + `mm/bmm` 미지원으로 FP32 인코더 225ms | +456ms | 같음 (인코더 198ms) |

- large-v2 분석과 달라진 점: v2 디코더 행렬곱이 large-v2에서는 FP32(`gemvx_f32`)로 돌았지만, v3 엔진에서는 TensorRT가 FP16 입력 GEMV를 골라 주원인이 attention으로 바뀌었다.
- TRT-LLM INT8은 weight-only GEMV가 FP16보다 느리고(1.72 vs 1.65ms/토큰) 대기가 약간 짧아 E2E가 비슷하다.

## 결론

- **large-v3는 TensorRT-LLM이 가장 빠르다.** HF 대비 4.6~4.7배이고 텍스트가 같다. FP16과 INT8 weight-only 차이는 1% 안이다. 디코딩용 attention(`mmha`, 실제 길이만 계산)과 M=1 GEMV 덕분이다. 다음은 TRT 8.6 자체 구현 v2(KO 4.0배, attention이 2배 느림), CTranslate2 FP16(3.3배) 순.
- **large-v3-turbo는 자체 구현 v2가 가장 빠르다**(KO 117ms, 3.8배). TensorRT-LLM FP16은 133ms다. 디코더가 4층이라 토큰당 GPU 시간이 0.7ms 정도로 짧고, 그러면 TRT-LLM의 step당 CPU 대기(0.23ms)와 샘플링 등 작은 커널(0.20ms)이 크게 보인다. v2는 CUDA graph + GPU greedy 루프라 이 비용이 거의 없다. GPU 커널만 보면 TRT-LLM이 더 빠르고, 인코더는 둘 다 15~16ms다.
- **batch 1에서 INT8은 이득이 거의 없었다**(CT2는 오히려 느리고, TRT-LLM은 v3에서 FP16과 1% 안, turbo에서 2~8% 느림). **Torch-TensorRT 1.4.0 `torch.compile`은 오히려 느렸다**(`mm/bmm` 미지원, 디코더 재컴파일).
- **Whisper가 꼭 필요하지 않으면** Parakeet TDT v3(영어·유럽어)나 Cohere Transcribe 2.0(한국어 포함 14개 언어)를 fast-gpu-asr로 돌리는 쪽이 공개 영어 WER도 낮고, batch 1 지연은 large-v3 최고 백엔드보다 3~13배 짧고, 처리량은 4~10배 높다.
