
### parakeet-tdt-0.6b-v3

| 백엔드 | 정밀도 | EN 5.9초 p50 (ms) | KO 30초 p50 (ms) | 처리량 RTFx (bs 64) | 기준 출력과 |
|---|---|---:|---:|---:|---|
| fast-gpu-asr | bf16 | 9.5 | – | 1,958.1 | 같음 |
| NeMo | bf16 | 70.1 | – | 969.3 | 같음 |
| HF transformers | bf16 | 102.8 | – | 360.4 | 같음 |
| NeMo | fp32 | 52.2 | – | 315.7 | 같음 |

### cohere-transcribe-2.0

| 백엔드 | 정밀도 | EN 5.9초 p50 (ms) | KO 30초 p50 (ms) | 처리량 RTFx (bs 64) | 기준 출력과 |
|---|---|---:|---:|---:|---|
| fast-gpu-asr | bf16 | 34.4 | 174.2 | 781.7 | 같음 |
| HF transformers | bf16 | 368.9 | 1,970.2 | 178.5 | 같음 |

### cohere-transcribe-2.0-nano

| 백엔드 | 정밀도 | EN 5.9초 p50 (ms) | KO 30초 p50 (ms) | 처리량 RTFx (bs 64) | 기준 출력과 |
|---|---|---:|---:|---:|---|
| fast-gpu-asr | bf16 | 17.0 | 89.2 | 2,085.2 | CER 0.0056 |
| HF transformers | bf16 | 237.9 | 1,489.5 | 292.7 | 같음 |

### whisper-large-v3 처리량 (지연은 results/large-v3/RESULTS.md)

| 백엔드 | 정밀도 | 처리량 RTFx (bs 64) |
|---|---|---:|
| TensorRT-LLM | fp16 | 199.0 |
| HF transformers | fp16 | 156.5 |
| CTranslate2 | float16 | 91.5 |

### whisper-large-v3-turbo 처리량 (지연은 results/large-v3-turbo/RESULTS.md)

| 백엔드 | 정밀도 | 처리량 RTFx (bs 64) |
|---|---|---:|
| HF transformers | fp16 | 299.2 |
| TensorRT-LLM | fp16 | 281.7 |
| CTranslate2 | float16 | 117.8 |

### 종합 Top-5

정렬: 공개 영어 WER 구간(< 6% / 6~8% / ≥ 8%) 안에서 A100 처리량이 높은 순. 모델마다 가장 빠른 백엔드 한 줄.

| 순위 | 모델 | 영어 평균 WER % (리더보드) | 한국어 CER % (FLEURS) | EN p50 (ms) | KO p50 (ms) | RTFx (bs 64) | 백엔드 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | CohereLabs/cohere-transcribe-2.0-nano | 5.77 | 2.67 | 17.0 | 89.2 | 2,085.2 | fast-gpu-asr bf16 |
| 2 | CohereLabs/cohere-transcribe-2.0 | 4.97 | 2.28 | 34.4 | 174.2 | 781.7 | fast-gpu-asr bf16 |
| 3 | nvidia/parakeet-tdt-0.6b-v3 | 7.04 | 미지원 | 9.5 | – | 1,958.1 | fast-gpu-asr bf16 |
| 4 | openai/whisper-large-v3-turbo | 8.75 | – | 37.7 | 116.9 | 299.2 | 지연 custom TRT v2 fp16 / 처리량 HF transformers fp16 |
| 5 | openai/whisper-large-v3 | 8.24 | 2.69 | 123.2 | 565.6 | 199.0 | 지연 TensorRT-LLM int8 / 처리량 TensorRT-LLM fp16 |

정확도 출처: Open ASR Leaderboard v1.19.1 (15-12-2026) English short-form 9개 세트 평균 WER (2026-12-17 확인), 한국어는 Cohere Transcribe 2.0 모델 카드의 FLEURS CER (Cohere 자체 측정). 속도는 이 저장소에서 A100 80GB 1장으로 잰 값.
