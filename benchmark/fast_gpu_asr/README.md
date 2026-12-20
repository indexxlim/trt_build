# fast-gpu-asr (Whisper 이식 기록)

[fast-gpu-asr](https://github.com/SoundsGoodAI/fast-gpu-asr) 0.3.0은 TensorRT 11 + CuPy로 만든 ASR 추론 엔진이다.
공식 지원은 Zipformer, Parakeet TDT/CTC, Cohere Transcribe이고 **Whisper는 지원하지 않는다**.

- Parakeet TDT / Cohere Transcribe 측정은 [../asr_models/](../asr_models/)에 있다 (공식 지원 모델이라 그대로 쓴다).
- 이 폴더는 Whisper를 fast-gpu-asr의 AED 런타임에 직접 얹어 본 변환 코드다. **Whisper 비교표에는 넣지 않았다.**
  TensorRT 기반이라 이미 표에 있는 custom TRT / TensorRT-LLM과 같은 계열이고, 더 빠르지도 않았다.

## 파일

| 파일 | 내용 |
|---|---|
| `export.py` | Whisper(HF) → encoder / cross-K·V / decoder step TensorRT 엔진. `WHISPER_VARIANT`로 large-v3(기본), large-v3-turbo, large-v2 |
| `bench.py` | 위 엔진 + fast-gpu-asr `AEDGreedyDecoder`로 지연 측정. 결과는 `../experiments/out/fast_gpu_asr_<variant>-fp16.json` |
| `requirements.txt` | conda env `fast_gpu_asr` (Python 3.12, TensorRT 11.5, cupy-cuda13x, CPU torch) |
| `../experiments/fast_gpu_asr_port_check.py` | 이식한 가중치를 FP32 eager로 돌려 HF와 같은 토큰이 나오는지 확인 |
| `../experiments/fast_gpu_asr_step_time.py` | decoder step 시간과 TensorRT 레이어별 비율 |

```bash
conda activate fast_gpu_asr
WHISPER_VARIANT=large-v3 CUDA_VISIBLE_DEVICES=0 python benchmark/fast_gpu_asr/export.py   # models/whisper-large-v3-fp16 (약 6GB, gitignore)
WHISPER_VARIANT=large-v3 CUDA_VISIBLE_DEVICES=0 python benchmark/fast_gpu_asr/bench.py
```

## 이식 방법

- fast-gpu-asr의 decode attention 플러그인은 head_dim 128만 받는다. Whisper는 64라서 head마다 q/k/v 가중치를 0으로
  채워 128로 늘리고, softmax 스케일이 1/√128이 되므로 q에 √2를 곱한다. out_proj 입력 쪽도 0 열을 넣는다.
- LayerNorm은 FP32로 둔다 (FP16이면 overflow).
- 128-mel(v3/turbo)은 `config.num_mel_bins`를 따라간다. 토큰 id(`<|transcribe|>` 등)는 tokenizer에서 읽는다.
- suppress_tokens 규칙은 적용하지 않는다 (fast-gpu-asr 디코더가 plain greedy).

## 결과 (A100, batch 1)

| variant | 인코더 | E2E EN | E2E KO | HF와 출력 |
|---|---:|---:|---:|---|
| large-v2 | 14.1 ms | 246.5 ms | 936.8 ms | EN 쉼표 1개 다름 |
| large-v3 | 15.0 ms | 274.8 ms | 1,055.0 ms | EN 쉼표 1개 다름, KO 같음 |

large-v3는 다른 작업이 있던 GPU에서 변환이 되는지만 확인한 값이다. EN 차이는 FP16 near-tie
(FP32 eager 이식은 HF와 똑같고, 쉼표 자리 logit 차이가 0.073). 느린 이유: batch 1에서 cross-attention용
decode_attention 플러그인이 step 시간의 43.7%를 쓴다 (블록 20개만 떠서 GPU를 못 채움). 자세한 것은 EXPERIMENTS.md E14.
