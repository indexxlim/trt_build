# 백엔드별 프로파일링: TensorRT-LLM과 왜 차이 나는가 (large-v3 / large-v3-turbo)

> large-v2 분석(2026-10)은 [README_v2.md](README_v2.md).

FP16, 한국어 샘플(30초, 124토큰)의 E2E 1회를 warmup 2회 뒤에 프로파일링했다. 2026-12-21에 large-v3는 빈 GPU 0, turbo는 빈 GPU 1에서 백엔드 하나씩 순서대로 돌렸다. 수치 원본은 [large-v3/PROFILE.md](large-v3/PROFILE.md), [large-v3-turbo/PROFILE.md](large-v3-turbo/PROFILE.md)이고 `analyze.py`가 만든다. E2E는 프로파일러 없이 잰 최종 표 값(12-18 빈 GPU 0)이다.

```bash
WHISPER_VARIANT=large-v3 GPU=0 bash benchmark/profiling/run_profile.sh    # 백엔드별 cProfile + nsys (TRT-LLM은 torch profiler)
WHISPER_VARIANT=large-v3 python benchmark/profiling/analyze.py             # -> large-v3/PROFILE.md
python benchmark/experiments/kernel_families.py                           # 디코더 커널 종류별 비교 -> experiments/out/kernel_families_v3.txt
WHISPER_VARIANT=large-v3 python benchmark/experiments/v2_step_time.py      # v2 graph 1 step 실측 (프로파일러 없음)
```

| 도구 | 보는 것 |
|---|---|
| **nsys** 2023.2.3 (`-t cuda,nvtx,osrt --cuda-graph-trace=node`) | GPU 커널별 시간, CUDA API. CUDA graph 안의 커널도 노드 단위로 기록 |
| **torch profiler** (Kineto/CUPTI) | TensorRT-LLM 전용(nsys 2023.2가 CUDA 13 앱을 못 잡음). 짧은 실행은 이벤트가 안 넘어와서 3번 돌리고 가운데 회차만 쓴다 |
| **cProfile** | Python 함수별 자체 시간 |

## 1. TensorRT-LLM FP16 대비 차이 분해

E2E = 인코더 + 디코더 GPU(디코더 구간에서 커널이 돈 시간) + 디코더 대기(GPU가 CPU를 기다린 시간). Δ는 TensorRT-LLM FP16과의 차이(ms).

### whisper-large-v3 (디코더 32층)

| 백엔드 | E2E | ΔE2E | 인코더 (Δ) | 디코더 GPU (Δ) | 디코더 대기 (Δ) | GPU/토큰 | 커널/토큰 | **차이의 주원인** |
|---|---|---|---|---|---|---|---|---|
| **TensorRT-LLM FP16** | **572** | 0 | 16 | 454 | 102 | **3.66ms** | 482 | 기준 |
| TensorRT-LLM INT8 | 566 | −6 | 17 (+1) | 472 (+18) | 77 (−25) | 3.80ms | 483 | INT8 GEMV가 FP16보다 느린 만큼 대기가 줄어 상쇄 |
| 자체 구현 v2 (CUDA graph) | 655 | +83 | 18 (+2) | 620¹ (+166) | 약 0 (−102) | 5.00ms¹ | 634 | **attention**: cross-attention `mha_v1`, 정적 448 길이 self-attention |
| CTranslate2 FP16 | 800 | +228 | 62 (+46) | 556 (+102) | 181 (+80) | 4.48ms | 904 | 잘게 쪼갠 커널(elementwise, LN, softmax 따로) + launch 대기 + 인코더 |
| 자체 구현 v1 (KV) | 1050 | +478 | 18 (+1) | 728 (+274) | 305 (+203) | 5.87ms | 746 | 32x32 tensor GEMM, 긴 query용 `mha_v2`, 동적 shape enqueue |
| NNDF non-KV | 1100 | +528 | 42 (+26) | 929 (+475) | 130 (+28) | 7.49ms | 447 | KV cache 없이 매 step 전체 재계산 |
| CTranslate2 INT8 | 1109 | +537 | 55 (+39) | 839 (+385) | 215 (+113) | 6.77ms | 1206 | INT8 GEMM과 (역)양자화 |
| HF transformers | 2644 | +2072 | 49 (+33) | 701 (+246) | 1895 (+1793) | 5.65ms | 836 | **대기**: Python op dispatch (GPU 72% 유휴) |
| `torch_tensorrt` 인코더 | 2849 | +2277 | 225 (+208) | 650 (+196) | 1975 (+1873) | 5.24ms | 836 | HF와 같은 대기 + FP32 인코더(`ampere_sgemm`) |

### whisper-large-v3-turbo (디코더 4층)

| 백엔드 | E2E | ΔE2E | 인코더 (Δ) | 디코더 GPU (Δ) | 디코더 대기 (Δ) | GPU/토큰 | 커널/토큰 | **차이의 주원인** |
|---|---|---|---|---|---|---|---|---|
| **자체 구현 v2 (CUDA graph)** | **117** | **−16** | 15 (−1) | 101 (+13) | 1 (−27) | 0.82ms | 110 | **CPU 대기가 없음**. GPU는 TRT-LLM보다 느림 |
| TensorRT-LLM FP16 | 133 | 0 | 16 | 88 | 28 | **0.71ms** | 89 | 기준 |
| TensorRT-LLM INT8 | 136 | +3 | 17 (+1) | 91 (+3) | 27 (−1) | 0.74ms | 89 | FP16과 비슷 |
| CTranslate2 FP16 | 169 | +37 | 54 (+38) | 82 (−7) | 33 (+5) | 0.66ms | 120 | **인코더** (디코더 GPU는 가장 짧음) |
| 자체 구현 v1 (KV) | 174 | +41 | 15 (−1) | 105 (+17) | 53 (+25) | 0.85ms | 103 | 동적 shape enqueue와 step마다 동기화 |
| CTranslate2 INT8 | 220 | +87 | 55 (+39) | 126 (+37) | 40 (+11) | 1.01ms | 160 | 인코더 + INT8 GEMM |
| NNDF non-KV | 248 | +116 | 42 (+26) | 135 (+47) | 71 (+43) | 1.09ms | 73 | 매 step 재계산 + 인코더 |
| HF transformers | 449 | +316 | 40 (+24) | 94 (+6) | 314 (+286) | 0.76ms | 119 | **대기**: Python op dispatch (GPU 70% 유휴) |
| `torch_tensorrt` 인코더 | 589 | +456 | 198 (+182) | 91 (+2) | 300 (+272) | 0.73ms | 119 | FP32 인코더 + HF와 같은 대기 |

- ¹ v2는 nsys가 CUDA graph를 노드 단위로 기록하면서 시간을 부풀린다(large-v3 nsys busy 5.21, 커널 합 5.77ms/step). CUDA event로 graph replay를 프로파일러 없이 잰 **5.00ms/step**(turbo 0.91ms/step)을 썼다. `experiments/out/v2_step_time_v3.txt`
- 경계: 인코더와 디코더는 "디코더 첫 step에만 나오는 커널이 처음 나온 위치"로 나눴다. NNDF non-KV는 디코더 전용 커널이 없어서 따로 잰 인코더 시간으로 나눴다. v2 디코더 경계 커널 이름이 large-v2의 `gemvx_f32`에서 v3는 `gemvx_f16f16_f32_f32`로 바뀌어 `gemvx`로 잡는다.
- 측정 날짜와 GPU가 다르면 수치가 몇 % 흔들린다. 예: TRT-LLM FP16 KO는 12-18 GPU 0에서 572ms, 12-21 GPU 2에서 541~545ms.

### 디코더 GPU 시간을 커널 종류별로 (ms/토큰, 프로파일러 아래 커널 합)

| 백엔드 | 행렬곱 | attention | fused (LN, residual, 활성화) | KV 쓰기, reshape | 샘플링, 기타 | 합 |
|---|---|---|---|---|---|---|
| **large-v3 TRT-LLM FP16** | **1.65** (`cudaCoreGemm` 193회) | **1.09** (`mmha` 64회, 평균 17us) | 0.69 | – | 0.24 | 3.66 |
| large-v3 TRT-LLM INT8 | 1.81 (weight-only 1.72 + lm_head) | 1.08 | 0.69 | – | 0.23 | 3.80 |
| large-v3 자체 구현 v2 | 2.27 (`gemvx` FP16 1.30 + 32x32 GEMM 0.88 + 기타) | **2.29** (`mha_v1` 67회) | 0.73 | 0.40 | 0.09 | 5.77 (실제 5.00) |
| large-v3 자체 구현 v1 | 2.46 (32x32 GEMM 1.96 + 기타 0.51) | 1.78 (`mha_v2` 64회) | 1.19 | 0.40 | 0.09 | 5.92 |
| turbo TRT-LLM FP16 | 0.28 | 0.13 | 0.10 | – | **0.20** (샘플링 0.14 + 기타 0.06) | 0.71 |
| turbo 자체 구현 v2 | 0.36 | 0.28 | 0.11 | 0.05 | 0.09 | 0.89 (실제 0.91²) |

² turbo v2의 CUDA event 값(0.91)은 graph replay 사이 간격까지 포함한다. E2E(117ms) = 인코더 15 + 디코더 101 + 대기 1과 맞는다.

## 2. large-v3: 자체 구현 v2가 TRT-LLM보다 느린 이유 (+83ms)

디코더 GPU는 v2가 토큰당 1.34ms 느리고(5.00 vs 3.66), CPU 대기는 v2가 0.82ms 적다(0 vs 0.82). 나머지는 커널 효율 차이다.

| 원인 | 토큰당 차이 (커널 합 기준) | 근거 |
|---|---|---|
| **attention** | **+1.20ms** | 층마다 `mha_v1` 2개. self-attention은 1회 20us인데 **첫 step과 마지막 step이 같다**(20.2 vs 20.3us). 정적 shape라서 KV cache 448칸 전체를 매번 계산한다. cross-attention(1500프레임)은 1회 48us이고 grid가 20(=head 수)이라 SM 108개를 다 못 쓴다. TRT-LLM `masked_multihead_attention`은 실제 길이만 보고 1회 평균 17us다 |
| 행렬곱 | +0.62ms | `gemvx`(M=1, FP16 가중치) 1.30ms는 TRT-LLM `cudaCoreGemm`(1.65ms)보다 오히려 빠르다. 대신 fc1과 qkv 쪽이 tensor core 32x32 타일 GEMM(0.88ms, 층당 2회)으로 돌아간다 |
| fused 조각, KV 쓰기 | +0.44ms | Myelin 커널 303개/토큰(TRT-LLM 194개), KV cache 쓰기용 `Mov`/`Res` 0.40ms |
| 샘플링, 기타 | −0.15ms | v2는 GPU argmax만(0.09ms), TRT-LLM은 penalty, softmax, top-k, bad words 커널(0.14ms)과 기타 작은 커널(0.08ms), 합 0.24ms |
| CPU 대기 | **−0.82ms** | v2는 CUDA graph replay + GPU greedy 루프라 대기가 없다. TRT-LLM C++ executor는 step마다 0.82ms를 기다린다 |

- **large-v2 분석과 달라진 점**: large-v2에서는 v2 디코더 GEMV가 FP32(`gemvx_f32`, 가중치 3.2GB/토큰)로 돌아 행렬곱이 주원인이었다. large-v3 엔진에서는 TensorRT가 FP16 입력 GEMV(`gemvx_f16f16_f32_f32`)를 골라서 이 문제가 없어졌다. 같은 코드와 같은 빌드 옵션이고, TensorRT tactic 선택이 달라진 것이다.
- **고칠 방향**(측정 전 예상): self-attention을 실제 길이까지만 보게 하거나(동적 길이 또는 길이별 엔진 몇 개), cross-attention을 key 방향으로 나눠 블록 수를 늘리면(TRT-LLM `mmha`의 multi-block, fast-gpu-asr `decode_attention`과 같은 문제) attention 차이 대부분이 줄어든다.

## 3. large-v3-turbo: 자체 구현 v2가 TRT-LLM보다 빠른 이유 (−16ms)

turbo는 디코더가 4층이라 토큰당 GPU 시간이 짧다(TRT-LLM 0.71ms). 그래서 **step마다 붙는 고정 비용**이 순위를 바꾼다.

- **CPU 대기**: TRT-LLM은 step마다 0.23ms를 기다린다(토큰 124개 → 28ms). v2는 대기가 1ms 안쪽이다.
- **샘플링 고정 비용**: TRT-LLM의 penalty, softmax, top-k, bad words 커널(0.14ms)과 기타 작은 커널이 0.20ms/토큰으로 디코더 GPU 시간의 28%다(32층 v3에서는 6%). v2는 GPU argmax 하나(0.09ms 안쪽)다.
- GPU 커널만 보면 TRT-LLM이 더 빠르다(0.71 vs 0.82ms/토큰). v2의 attention 문제(정적 448 self-attention, 블록 20개 cross-attention)는 turbo에서도 그대로다(0.28 vs 0.13ms).
- 인코더는 둘 다 15~16ms로 같다(turbo도 인코더는 32층).
- **CTranslate2**는 turbo에서 디코더 GPU가 가장 짧지만(0.66ms/토큰) 인코더가 54ms로 3배라서 3위에 그친다.

## 4. 다른 백엔드

- **CTranslate2 FP16** (v3 +228ms): 행렬곱(cuBLAS `gemvx`)은 무난하지만 elementwise 1.07, LayerNorm 0.41, softmax 0.30ms/토큰이 각각 별도 커널이다(904개/토큰). 디코더 대기 181ms, 인코더 62ms(TRT 계열 16~18ms).
- **CTranslate2 INT8** (v3 +537ms): INT8 GEMM이 4.58ms/토큰으로 FP16(2.68ms)보다 느리다. batch 1에서는 (역)양자화 비용이 대역폭 절약보다 크다.
- **TensorRT-LLM INT8**: weight-only GEMV가 FP16보다 느리다(1.72 vs 1.65ms/토큰). 이번 측정에서는 대기가 조금 짧아 E2E가 비슷하게 나왔다.
- **자체 구현 v1** (v3 +478ms): 동적 shape라서 TensorRT가 M=1 행렬곱에 32x32 tensor core 타일(1.96ms)과 긴 query용 `mha_v2`(1.78ms)를 쓴다. step마다 enqueue와 `.item()` 동기화로 대기가 305ms다.
- **NNDF non-KV** (v3 +528ms): KV cache 없이 매 step 지금까지의 토큰 전체로 디코더를 다시 돌린다. 행렬곱 4.43, attention 2.22ms/토큰.
- **HF transformers** (v3 +2072ms): GPU는 701ms만 일하고 1895ms를 기다린다. cProfile 상위가 `torch._C._nn.linear`, `modeling_whisper.py` forward다(Python op dispatch, 커널 836개/토큰).
- **`torch.compile(backend="torch_tensorrt")`** (v3 +2277ms): 디코더는 HF 그대로이고, 인코더는 `aten.mm/bmm` 미지원으로 FP32(`ampere_sgemm`)가 남아 225ms다.

## 5. 결론

- **large-v3 (디코더 32층)**: 토큰당 GPU 시간이 승부를 가른다. TRT-LLM이 디코딩용 attention(`mmha`)과 M=1 GEMV로 가장 빠르다. 자체 구현 v2는 행렬곱과 CPU 대기에서는 앞서지만 attention이 2배 느려 +83ms다.
- **large-v3-turbo (디코더 4층)**: 토큰당 GPU 시간이 짧아서 step마다 붙는 CPU 대기와 샘플링 비용이 순위를 가른다. CUDA graph + GPU 루프로 이 비용이 없는 v2가 TRT-LLM보다 16ms 빠르다.
- 두 모델 모두 인코더는 TensorRT 엔진(15~18ms)이 CTranslate2(54~62ms), HF(40~49ms)보다 빠르고, HF 계열은 Python dispatch 대기가 E2E의 70% 이상이다.
