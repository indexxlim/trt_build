# 실험 로그

whisper-large-v2 TensorRT 추론을 고치고 백엔드를 비교하면서 한 실험을 시간순으로 적었다(2026-10-18 ~ 10-24). E14부터는 12-17에 large-v3 / large-v3-turbo로 옮기고 Parakeet TDT, Cohere Transcribe를 더한 기록이다. 각 항목에 목적, 조건, 결과, 결론을 적고, 수치를 다시 낼 수 있는 스크립트를 붙였다. 최종 결과와 결론은 [README.md](README.md)에 있다.

장비는 A100-SXM4-80GB 8장, 드라이버 580(CUDA 13.0)이다. GPU를 다른 학습과 같이 쓴 측정은 **(GPU 공유)**로 표시했다. 최종 수치는 모두 빈 GPU에서 다시 쟀다.

## 한눈에 보기

| # | 날짜 | 실험 | 핵심 결과 | 스크립트 / 근거 |
|---|---|---|---|---|
| E1 | 10-18 | 원본 노트북 에러 수정 | 버그 3개를 고친 뒤 TRT FP16 243ms vs HF 560ms (2.3배), 텍스트 일치 | `notebooks/whisper2.ipynb` (git `74f9c1c`) |
| E2 | 10-19 | LayerNorm FP16 overflow 측정 | 인코더 마지막 LayerNorm의 (x−mean)² 최대 229,774 > 65504 → opset 17로 해결 | `experiments/layernorm_overflow.py` |
| E3 | 10-19 | KV cache TRT 자체 구현 v1 | HF와 텍스트 일치. 인코더 FP16 42 → 20ms | `Whisper/trt_kv.py`, `experiments/validate_trt_kv.py` |
| E4 | 10-21 | Torch-TensorRT 1.4.0 미지원 op | `aten.mm/bmm`, softmax, LayerNorm, GELU 등 미지원 → 행렬곱이 PyTorch에 남음 | `experiments/torchtrt_unsupported_ops.py` |
| E5 | 10-21 | Torch-TensorRT 디코더 컴파일 | tiny에서도 첫 실행 1165초, 두 번째 79초(재컴파일 171회) → 사용 불가 | `experiments/torchtrt_decoder_recompile.py` |
| E6 | 10-21 | CTranslate2, TensorRT-LLM 환경 구성 | CUDA 13, LD_LIBRARY_PATH, user site 문제를 해결 | `ct2/`, `trtllm/` README |
| E7 | 10-21 | 1차 전체 벤치 **(GPU 공유)** | 순위는 최종과 같지만 절대값이 1.1~1.8배 느림 → 폐기하고 E10으로 대체 | - |
| E8 | 10-23 | 1차 프로파일링 **(GPU 공유)** | 병목 유형을 파악. HF logits processor 원인은 E11에서 정정 | - |
| E9 | 10-23 | 자체 구현 v2 (정적 shape + CUDA graph) | `0×−inf=NaN` 버그 수정 후 텍스트 일치. v1 대비 1.44배 | `Whisper/trt_kv.py`, `experiments/validate_trt_kv.py` |
| E10 | 10-23 | **최종 벤치 (빈 GPU)** | TRT-LLM FP16 548ms(4.9배), v2 724ms(3.7배), CT2 802ms(3.4배) | `run_all.sh`, `results/` |
| E11 | 10-24 | **최종 프로파일링 (빈 GPU)** + 차이 분해 | TRT-LLM 대비 차이를 인코더 / 디코더 GPU / CPU 대기로 분해 | `profiling/` |
| E12 | 10-24 | v2 step 실측 (프로파일러 없음) | 5.38ms/step (nsys 노드 기록은 6.30, 17% 부풀림) | `experiments/v2_step_time.py` |
| E13 | 10-24 | TRT-LLM vs 자체 구현 토큰당 비교 | 가중치 바이트와 실효 대역폭: TRT-LLM 1.01TB/s, v2는 FP32라 3.2GB/토큰 | `experiments/head_to_head.py` |
| E14 | 12-17 | fast-gpu-asr에 Whisper 이식 | head_dim 64→128 zero padding으로 동작, HF와 EN 쉼표 1개 차이(FP16 near-tie). v2 EN 246ms로 TRT-LLM보다 느림 → 표에서 뺌 | `fast_gpu_asr/`, `experiments/fast_gpu_asr_*.py` |
| E15 | 12-17 | large-v3 / turbo 이전 | 128-mel, vocab 51866, suppress 규칙이 generation_config로 이동, turbo max_length 누락, env `trt` 교체 등 7가지 대응 | `common.py`, 각 bench |
| E16 | 12-17 | Parakeet TDT, Cohere Transcribe 2.0 추가 | 백엔드 출력은 기준과 같음. fast-gpu-asr가 HF 대비 지연 10배+, 처리량 5배+ | `asr_models/` |
| E17 | 12-17 | 최종 측정 중 GPU 공유 발생 **(GPU 공유)** → 12-18 빈 GPU로 재측정 | 측정 도중 다른 학습이 같은 GPU에서 시작 → 중단, `other_processes` 기록 추가 후 빈 GPU 대기 실행. 12-18 03:54~04:24 빈 GPU 0에서 전체 재측정 | `run_when_idle.sh` |
| E18 | 12-21 | **v3 / turbo 프로파일링 (빈 GPU)** | v3: v2와 TRT-LLM의 차이는 attention(정적 448 self-attn, 블록 20 cross-attn). turbo: TRT-LLM step당 CPU 대기 + 샘플링 비용 때문에 v2가 빠름. torch profiler 짧은 실행 누락 수정 | `profiling/`, `experiments/kernel_families.py`, `experiments/v2_step_time.py` |

---

## E1. 원본 노트북 에러 수정 (10-18)

- **목적**: `notebooks/whisper.ipynb` 마지막 부분의 에러와 결과 불일치를 고친다.
- **조건**: 새 conda env `trt`(python 3.8)에 torch 2.0.1, transformers 4.24.0, tensorrt 8.6.1, polygraphy 0.48.1, onnx 1.14.1을 설치했다. NGC 인덱스는 접속이 안 돼서 PyPI만 썼다. PyAV는 소스 빌드가 실패해서 바이너리 휠 12.3.0으로 고정했다. Docker는 필요 없었다.
- **원인 3가지**
  1. `WhisperTRTEncoder.forward`가 CPU 입력을 `.int()`로 캐스팅해서 mel 특징이 잘렸다. 원본의 "Encoder output이 다름!!"이 이것이다. `Whisper/trt.py`를 `.float()`로 고쳤다.
  2. TRT 디코더에 **한국어 뉴스**의 인코더 출력을 넣고 librispeech 정답과 비교했다(그래서 `False`, `" you"`).
  3. `cuda:1`과 `cuda`가 섞여 있었고, NNDF가 `archived_models/`로 이동해 import가 깨져 있었다.
- **결과 (빈 GPU)**: TRT FP16 E2E EN 243ms vs HF FP16 cache 560ms(2.3배). FP32와 FP16 모두 영어·한국어 텍스트가 HF와 같았다. 다만 FP16 인코더 시간이 FP32와 같았다(42ms). 이건 E2에서 이어서 본다.

## E2. LayerNorm FP16 overflow 측정 (10-19)

- **목적**: NNDF 코드가 large 모델 인코더를 일부러 FP32로 빌드하는 이유("FP16 overflow")를 수치로 확인한다.
- **방법**: large-v2 인코더의 모든 LayerNorm 입력에 hook을 걸어 max|x|와 (x−mean)²를 잰다(librispeech 샘플, CPU).
- **결과**

  | LayerNorm | max\|x\| | max (x−mean)² |
  |---|---|---|
  | `layer_norm` (마지막) | 480.8 | **229,774** |
  | `layers.31.*` | 331.9 | **109,374** |
  | `layers.30.*` | 163.3 | 26,377 |

  FP16 최댓값 65504를 넘는 LayerNorm이 3개(합 기준으로는 5개)다.
- **결론**: opset 12는 LayerNorm을 `Pow`/`ReduceMean`으로 풀어서 내보낸다. 그래서 TRT FP16에서 제곱이 inf가 된다. PyTorch는 LayerNorm 내부를 FP32로 계산해서 문제가 없다. **opset 17**로 export하면 `LayerNormalization` → TRT `INormalizationLayer`(내부 FP32)가 되어 해결된다. 실제로 인코더 FP16이 42 → 20ms로 줄었다(GPU 공유 측정).
- **재현**: `CUDA_VISIBLE_DEVICES= python benchmark/experiments/layernorm_overflow.py`

## E3. KV cache TensorRT 자체 구현 v1 (10-19)

- **목적**: non-KV 엔진은 매 step 전체를 다시 계산하므로 KV cache를 붙인다.
- **문제**: NNDF의 KV 경로는 BART/T5 코드가 섞여 동작하지 않았다. export는 `kv/`·`non-kv/` 엔진을 만드는데, runner는 export하지도 않는 `cross_attention_kv_generator`를 찾는다.
- **구현**(`Whisper/trt_kv.py` v1)
  - 인코더 엔진이 디코더 32층의 cross K/V까지 한 번에 출력한다.
  - 디코더 엔진은 self K/V cache를 동적 길이로 입출력한다.
  - 둘 다 opset 17이다.
  - 첫 step의 빈 KV(길이 0)는 `data_ptr()==0`이라 TRT가 거부해서, 더미 주소를 넘기도록 수정했다.
- **검증**: torch 모듈 logits vs HF 오차 1e-5. tiny와 large-v2에서 FP32/FP16 모두 텍스트가 HF와 같았다.
- **당시 관찰 (GPU 공유)**: 디코더 1 step이 KV 8.6ms vs non-KV 7.6ms(최소값)로 KV가 빠르지 않았다. 커널 744개/step이었다. 원인은 E11에서 확정했다(동적 shape enqueue, `.item()` 동기화, M=1에 비효율적인 커널).

## E4. Torch-TensorRT 1.4.0 미지원 op (10-21)

- **목적**: 2023년 당시 `torch.compile(..., backend="tensorrt")`를 썼다면 어땠을지 확인한다.
- **조건**: `trt` env에 torch-tensorrt 1.4.0을 추가했다(torch 2.0.1, TRT 8.6.1 대응 버전, 다른 패키지 변경 없음).
- **결과**
  - **백엔드 이름**: 등록된 이름은 `torch_tensorrt`와 `aot_torch_tensorrt_aten`이다. `"tensorrt"`는 `KeyError`가 난다.
  - **dtype**: `.half()` 모델은 `Dtype mismatch` assert가 난다. FP32 모델에 `enabled_precisions={float, half}`를 줘야 한다.
  - **미지원 aten op**(`partition(verbose=True)`로 확인)
    - `mm`, `bmm`
    - `amax`, `exp`, `sum`, `reciprocal`(softmax)
    - `var_mean`, `sqrt`(LayerNorm)
    - `erf`(GELU)
    - `permute`, `clone`, `_unsafe_view`, `getitem`
    - 디코더 앞부분: `embedding`, `arange`, `where`, `lt`, `slice`, `full`
  - **변환 실패**: 인코더 conv1d에서 `linear convolution_1 has bias of type ITensor` 에러가 나고 PyTorch로 fallback된다.
  - **large-v2**: 그래프 분할 단계(`torch.fx dfs_find_cycle`)에서 `RecursionError`가 나서 인코더 전체가 PyTorch FP32로 돈다. `sys.setrecursionlimit(100000)`으로 우회하면 TRT 엔진 448개(elementwise 조각)가 만들어지지만, 행렬곱은 FP32 SGEMM으로 남는다. 컴파일에 약 6분 걸린다.
- **결론**: 이 버전에서 Whisper는 TRT 가속이 사실상 안 된다. 빈 GPU에서도 HF보다 느렸다(2911 vs 2712ms).
- **재현**: `CUDA_VISIBLE_DEVICES=0 python benchmark/experiments/torchtrt_unsupported_ops.py`

## E5. Torch-TensorRT 디코더 컴파일 (10-21)

- **목적**: 디코더까지 `torch.compile`하면 어떻게 되는지 본다.
- **결과 (whisper-tiny)**

  | 방식 | 첫 실행 | 두 번째 실행 | 그래프 수 |
  |---|---|---|---|
  | eager | 2.2초 | 226ms | - |
  | 인코더만 | 57.7초 | 168ms | 1 |
  | 인코더+디코더 | **1,165초** | **78,794ms** | 171 |

- **결론**: 1.4.0은 정적 shape만 지원한다. 그래서 KV cache 길이가 바뀌는 디코더는 step마다 재컴파일된다. large-v2에서는 측정하지 않았고, 벤치에는 인코더만 컴파일한 경우를 넣었다.
- **재현**: `CUDA_VISIBLE_DEVICES=0 python benchmark/experiments/torchtrt_decoder_recompile.py`

## E6. CTranslate2, TensorRT-LLM 환경 구성 (10-21)

| env | 문제 | 해결 |
|---|---|---|
| `trtllm` | TRT-LLM 1.2.1은 CUDA 13 빌드인데 PyPI torch 2.9.1은 cu128 → `libcublasLt.so.13` 에러 | `torch==2.9.1+cu130` |
| `trtllm` | `libnvrtc.so.13`을 못 찾음(pip `nvidia/cu13/lib`) | `activate.d`에서 `LD_LIBRARY_PATH` 추가 |
| `trtllm` | pyarrow 26이 numpy 2를 요구 | `pyarrow<18` |
| `ct2` | 셸 기본 `LD_LIBRARY_PATH=/usr/local/cuda-12.2/lib64` → `__nvJitLink` 심볼 에러 | `activate.d`에서 해제 |
| `ct2`, `trtllm` | pip이 `~/.local`(user site) 패키지를 "설치됨"으로 보고 env에 설치하지 않음 | `PYTHONNOUSERSITE=1` |
| `ct2` | ctranslate2 4.8 converter가 `from_pretrained(dtype=...)`를 씀 | transformers 4.57.3 |

TensorRT-LLM 빌드 설정은 batch 1, beam 1, 디코더 `max_seq_len 448`이다(예제 기본값 114로는 126토큰 출력을 처리하지 못한다).

## E7. 1차 전체 벤치 (10-21, GPU 공유) — 폐기

- 8개 GPU 모두 다른 학습이 48~99%를 쓰는 상태에서 GPU 3으로 측정했다.
- 결과(KO): HF 3048, NNDF non-KV 1879, v1 1895, CT2 1229, TRT-LLM 996ms. 순위는 최종(E10)과 같다. 하지만 절대값이 1.1~1.8배 느리고, 커널이 많은 TRT 계열일수록 더 느려졌다.
- 시분할 때문에 같은 커널이 9µs에서 2.5ms까지 튀었다. 그래서 E10(빈 GPU)으로 대체했다.

## E8. 1차 프로파일링 (10-23, GPU 공유) — 일부 정정

- 병목 유형(Python dispatch, 커널 launch, 재계산, M=1 커널)은 이때 파악했고 E11에서도 유지됐다.
- **정정**: "HF `SuppressTokensLogitsProcessor`가 254ms(E2E의 8%)를 쓴다"고 봤다. 하지만 빈 GPU(E11)에서는 13ms였다. GPU 공유로 밀린 GPU 작업을 이 동기화 지점에서 기다린 시간이었다(`cudaStreamSynchronize` 254 → 3.7ms).
- **도구 문제**: nsys 2023.2는 CUDA 13 앱(TRT-LLM)의 GPU trace를 못 잡았다. 그래서 torch profiler(Kineto/CUPTI cu13)로 대체했다.

## E9. 자체 구현 v2: 정적 shape + GPU 루프 + CUDA graph (10-23)

- **목적**: E3/E8에서 확인한 v1의 CPU 쪽 병목(동적 shape enqueue, 매 step 동기화)을 같은 TRT 8.6에서 없앤다.
- **구현**(`WhisperTRTKVGraph`)
  - self K/V를 고정 길이 448 버퍼로 두고 `pos` 마스크를 쓴다. 엔진은 새 토큰의 K/V만 출력한다.
  - suppress, 강제 프롬프트, argmax, EOT 판정을 모두 GPU 텐서 연산으로 한다.
  - step 하나를 CUDA graph로 캡처해 replay하고, EOT는 2 step 늦게 비동기로 확인한다.
- **버그**: suppress bias를 `-inf`로 두면 첫 토큰이 아닌 step에서 `0 × -inf = NaN`이 된다. torch `argmax`는 NaN을 최댓값으로 골라서 공백(220)만 반복 출력됐다. 유한한 −1e9로 바꿔 해결했다.
- **검증**: tiny에서 FP32/FP16 × graph 유무 4가지, large-v2 FP16 모두 텍스트가 HF와 같았다.
- **재현**: `V=openai/whisper-tiny CUDA_VISIBLE_DEVICES=0 python benchmark/experiments/validate_trt_kv.py`

## E10. 최종 벤치 (10-23, 빈 GPU)

- gloss_sim GPU 큐(`pose/gloss_sim/scripts/gpu_queue.py`, 메모리 2GB 미만 + 사용률 10% 미만일 때만 시작)의 `jobs.json` 맨 앞에 넣어, 빈 GPU 2를 받아 연달아 측정했다(20:54~20:59). Torch-TensorRT만 10-24 빈 GPU 0에서 측정했다.
- 결과는 [README.md](README.md#결과-빈-gpu-a100-sxm4-80gb)에 있다. TRT-LLM FP16 548ms(HF 대비 4.9배), v2 724ms(3.7배), CT2 FP16 802ms(3.4배), v1 1044ms, NNDF non-KV 1092ms, HF 2712ms이고, 모두 텍스트가 HF와 같았다.

## E11. 최종 프로파일링 + 차이 분해 (10-24, 빈 GPU 0)

- 9개 백엔드를 순서대로 nsys(TRT-LLM은 torch profiler)와 cProfile로 측정했다.
- **도구 문제와 해결**
  - `nsys stats`가 같은 이름의 CSV를 덮어쓰지 않아서 이전 실행 값이 남아 있었다 → `--force-overwrite true`
  - CUDA graph(v2)는 기본 설정에서 커널이 보이지 않는다 → `--cuda-graph-trace=node`
  - TRT-LLM INT8 GEMV(`weight_only::kernel`)가 GEMM으로 분류되지 않았다 → 분류 패턴 수정
- **차이 분해**
  - 인코더와 디코더는 "디코더 첫 step에만 나오는 커널"의 첫 등장 위치로 나눴다.
  - 경계 앞 GPU 시간이 인코더만 따로 잰 시간과 맞는지로 검증했다(HF 48.6 vs 47.5ms, v1 16.8 vs 17.2ms).
  - 예외 세 가지: NNDF non-KV는 따로 잰 인코더 시간을 썼다. TRT-LLM INT8은 `paged_kv` attention을 경계로 썼다. v2는 경계 앞에 복사가 섞인 것을 명시했다.
- 결과는 [profiling/README.md](profiling/README.md)에 있다.

## E12. v2 step 실측 (10-24)

- nsys 노드 기록 아래 v2 디코더 GPU는 6.30ms/step이었다. 그런데 실제 디코더 시간이 5.55ms/토큰이라 맞지 않았다(커널 합 7.33 > busy 6.30, graph 내부 커널이 겹침).
- CUDA event로 graph replay 126회를 프로파일러 없이 재니 **5.38ms/step**이었고, 인코더는 17.1ms였다.
- 그래서 v2의 커널 종류별 시간은 nsys 비율 × 5.38ms로 환산했다.
- **재현**: `CUDA_VISIBLE_DEVICES=0 python benchmark/experiments/v2_step_time.py`

## E13. TensorRT-LLM vs 자체 구현 토큰당 비교 (10-24)

- 디코더 행렬곱 가중치는 층당 22.9M개(self q/k/v/o + cross q/o + fc1/fc2) × 32층 = 734M개에, proj_out 66M개를 더해 약 800M개다(cross K/V projection은 인코더 쪽에서 1회).
- 토큰당 읽는 바이트를 GEMM 시간으로 나눠 실효 대역폭을 냈다.

  | | TRT-LLM FP16 | TRT-LLM INT8 | v2 | v1 |
  |---|---|---|---|---|
  | GEMM ms/토큰 | 1.59 | 1.78 | 2.54 (환산) | 2.66 |
  | 가중치 GB/토큰 | 1.60 | 0.87 | 3.20 (FP32) | 1.60 |
  | 실효 대역폭 | 1.01TB/s | 0.49TB/s | 1.26TB/s | 0.60TB/s |

- **결론**
  - v2는 커널 효율은 충분하지만 FP32라서 2배를 읽는다.
  - v1은 M=1에 tensor core 타일을 써서 대역폭이 낮다.
  - TRT-LLM INT8은 역양자화 비용 때문에 읽는 양이 절반이어도 빨라지지 않는다.
- **재현**: `python benchmark/experiments/head_to_head.py`(프로파일 CSV 필요)

## E14. fast-gpu-asr에 Whisper 이식 (12-17)

- **목적**: fast-gpu-asr 0.3.0(TensorRT 11 + CuPy)의 AED 디코더(8 step CUDA graph, decode attention 플러그인)가 Whisper에서도 빠른지 본다. 공식 지원 모델이 아니라 직접 export했다.
- **방법**: 플러그인이 head_dim 128만 받아서 q/k/v를 head마다 0으로 채워 64→128로 늘리고 q에 √2를 곱했다(softmax 스케일 보정). LayerNorm은 FP32.
- **결과 (large-v2, A100)**: 인코더 14.1ms, E2E EN 246.5ms / KO 936.8ms. FP32 eager 이식은 HF와 토큰까지 같고, FP16 엔진은 EN 쉼표 하나가 빠진다(그 자리 logit 차이 0.073, KO는 최소 0.008).
- 느린 이유: decoder step 7.27ms 중 cross-attention decode_attention 플러그인이 43.7%다. batch 1에서는 블록이 20개만 떠서 SM을 못 채운다.
- **결론**: TensorRT 기반이라 기존 custom TRT / TRT-LLM과 같은 계열이고 더 빠르지도 않아서 Whisper 비교표에는 넣지 않았다. 변환 코드만 `fast_gpu_asr/`에 남겼고 large-v3에서도 동작을 확인했다(EN 쉼표 같은 차이, KO 일치). 엔진(약 4~6GB)은 지웠다.
- **재현**: `fast_gpu_asr/README.md`, `experiments/fast_gpu_asr_port_check.py`, `experiments/fast_gpu_asr_step_time.py`, 결과 `experiments/out/fast_gpu_asr_*`

## E15. large-v3 / large-v3-turbo로 이전 (12-17)

v2는 이제 잘 안 쓰므로 표를 v3, turbo 두 개로 바꿨다. 기존 v2 결과는 `results/large-v2/`, `profiling/large-v2/`에 그대로 둔다. 바뀐 점과 대응:

1. **mel 128개**: ONNX export 더미 입력, TRT 프로파일이 80으로 고정돼 있었다 → `config.num_mel_bins`를 따른다(`Whisper/export.py`, `Whisper/trt.py`).
2. **vocab 51866** (`<|yue|>` 추가로 `<|transcribe|>` 50360, `<|notimestamps|>` 50364): transformers 4.24의 WhisperTokenizer가 v3를 못 읽는다 → `tokenizers`로 tokenizer.json을 직접 읽는다.
3. **suppress 규칙**: v3/turbo는 `config.json`의 suppress_tokens가 비었고(generation_config.json으로 옮겨감, 88개), turbo config의 begin_suppress는 [220, 50256]으로 틀렸다 → `common.apply_generation_rules()`가 generation_config를 읽어 덮어쓴다.
4. **turbo max_length**: config에 없어서 기본값 20 → custom TRT v1/v2가 20토큰에서 멈췄다. generation_config의 448을 쓴다.
5. **TensorRT-LLM**: 예제는 plain greedy라 v3 EN 앞에 `"`(토큰 1)가 붙었다 → suppress_tokens를 `bad_words_list`로 넣는다(시간 차이 118.3 vs 120.9ms로 무시할 만함). `--no-suppress`로 예제 그대로 돌릴 수 있다.
6. **NNDF**: `process_onnx`가 입력 ONNX 폴더의 파일을 모두 지워서 decoder 처리 중 encoder ONNX가 사라졌다 → encoder/decoder 폴더를 나눴다. v3 variant 등록에 `MAX_DECODER_WORKSPACE_MB`가 빠져 있던 것도 채웠다.
7. **conda env `trt`가 12-14에 다른 용도(py3.12)로 바뀌어 있었다**: 원래 환경은 `trt_bak_20261214`로 남아 있어서 `trt86`으로 복제하고 safetensors 0.4.5만 더했다(v3 가중치가 safetensors로만 배포). 기준 출력(reference)은 py311 env(transformers 4.55.2)로 만들었다.

- NNDF non-KV large-v3 EN은 HF와 쉼표 하나가 다르다(22 vs 23토큰). E14와 같은 자리의 FP16 near-tie다. turbo와 KO는 일치.

## E16. Parakeet TDT 0.6B v3, Cohere Transcribe 2.0 추가 (12-17)

- **목적**: Whisper와 함께 현재 상위권 오픈 모델 두 개를 같은 오디오, 같은 GPU에서 지연·처리량으로 비교한다. 정확도는 재지 않고 공개 수치를 인용한다(`asr_models/published_accuracy.json`).
- **조건**: 지연은 batch 1(EN 5.9초, KO 30초, Whisper 표와 같은 오디오). 처리량은 LibriSpeech test-clean 512개(1.14시간)를 batch 64로, 원래 순서대로 흘린 RTFx. Whisper 처리량도 같은 조건으로 따로 쟀다(`asr_models/whisper_throughput.py`, TRT-LLM은 batch 64 엔진을 새로 빌드).
- **백엔드**: Parakeet = NeMo 2.6.0(fp32, bf16) / HF transformers 5.27.1 / fast-gpu-asr(bf16, TDT greedy). Cohere 2.0, Nano = HF transformers / fast-gpu-asr(bf16, A100이라 FP8 없음). Parakeet v3는 한국어를 지원하지 않아 EN만.
- **출력 일치**: 기준(Parakeet=NeMo fp32, Cohere=HF)과 모두 같다. 예외는 Nano fast-gpu-asr KO 한 단어로, HF가 "폐양 열 용량", fast-gpu-asr가 "해양 열 용량"이다(bf16 near-tie, fast-gpu-asr 쪽이 맞는 말).
- **관찰 (12-17 GPU 1 1차 측정, 최종 수치는 E17 재측정)**:
  - NeMo bf16은 fp32보다 처리량이 6배 높다(RTFx 989 vs 156). fp32에서는 greedy 디코딩 대기가 batch 시간의 대부분이다.
  - Whisper는 입력을 30초로 패딩하고 turbo도 인코더가 32층 그대로라 처리량이 인코더에 묶인다. TRT-LLM(156)과 HF(149)가 거의 같다.
  - CTranslate2는 batch 64에서 HF보다 느리다(76). log-mel을 GPU로 옮겨도 같아서 CT2 자체 문제다.
- **환경**: `cohere_asr`(새로 만듦, Python 3.11), `nemo`(typing_extensions가 빠져 torch import가 안 돼서 4.14.1을 채움), `fast_gpu_asr`. vLLM은 Cohere 전용 Docker 이미지(`vllm/vllm-openai:cohere-asr-v2`)로만 지원되는데 루트 디스크 여유가 61GB뿐이라 하지 않았다.
- **재현**: `asr_models/README.md`

## E17. 최종 측정 중 GPU 공유 (12-17) → 빈 GPU 재측정 (12-18)

- GPU 0에서 최종 측정을 시작한 직후 같은 GPU에 다른 학습이 시작됐다. 1차 측정 끝부분(Whisper CT2/TRT-LLM 처리량, GPU 1)도 다른 학습과 겹쳤다.
- 겹친 실행은 중단했고, 결과 json에 같은 GPU의 다른 프로세스 목록(`other_processes`)을 남기게 했다.
- `run_when_idle.sh`가 다른 프로세스가 없는 GPU를 5분 연속 확인한 뒤 전체 측정을 다시 돌린다.
- 12-18 03:54에 GPU 0이 비어 시작했고 04:24에 끝났다. 결과 32개 모두 `other_processes`가 비어 있다. README 표는 이 값이다.
- 12-17 1차 값과 비교하면 대부분 몇 % 안이지만, NeMo fp32 처리량은 RTFx 156 → 316으로 크게 달랐다(fp32 greedy 디코딩 대기가 길어 흔들림이 큼). 표에는 12-18 값만 쓴다.

## E18. large-v3 / turbo 프로파일링 (12-21, 빈 GPU 0·1)

- **조건**: large-v3는 GPU 0, turbo는 GPU 1(둘 다 다른 프로세스 없음)에서 백엔드 9개를 순서대로. 한국어 E2E 1회, nsys(TRT-LLM은 torch profiler) + cProfile. E2E는 12-18 최종 표 값.
- **고친 것**:
  1. turbo TensorRT-LLM의 torch profiler trace에 CUDA 이벤트가 하나도 없었다. 같은 스크립트로 1회 실행이면 0개, 5회 실행이면 56,785개(회당 약 11,357개)였다. 짧은 실행에서는 CUPTI가 이벤트를 넘기지 않는다. large-v3도 1회 실행은 53,033개, 반복 실행 회당 60,133개라 **끝부분 약 12%가 빠져 있었다**. 그래서 torchprof는 3회 실행하고 가운데 회차 구간만 쓰게 바꿨다(`common._profile_once`). large-v2(10-24) TRT-LLM 분석도 1회 실행이라 커널 일부가 빠졌을 수 있다(엔진을 지워 다시 확인하지 않음).
  2. `analyze.py`의 커널 종류별 분해가 E2E 구간 밖 커널까지 셌다(반복 실행에서 3배). 구간으로 거르게 했다.
  3. v2 디코더 경계 커널 이름이 v3 엔진에서 `gemvx_f32` → `gemvx_f16f16_f32_f32`로 바뀌어 인코더가 0ms로 잡혔다. `gemvx`로 잡게 했다.
  4. 분해 표 제목의 토큰 수(126)가 v2 값으로 고정돼 있던 것을 reference에서 읽게 했다.
- **v2 실제 step 시간**(CUDA event, 프로파일러 없음): large-v3 4.995ms/step·인코더 17.7ms, turbo 0.908ms/step·인코더 16.4ms (`experiments/out/v2_step_time_v3.txt`). nsys 커널 합(5.77)보다 15% 작다.
- **v2 디코더 레이어별 시간은 못 쟀다**: TensorRT IProfiler를 붙여 봤지만 디코더 전체가 Myelin ForeignNode 하나로 묶여 레이어 2개만 보고됐다. 대신 nsys trace의 한 step 안 커널 순서(층마다 `mha_v1` 20us → GEMV → LN → GEMV → `mha_v1` 48us → ... → fc1 32x32 GEMM → fc2 GEMV)로 역할을 맞췄다.
- **결과 (large-v3, 토큰당, 커널 합 기준)**: TRT-LLM FP16 3.66ms = 행렬곱 1.65 + `mmha` 1.09 + fused 0.69 + 샘플링 등 0.24. v2 5.77ms(실제 5.00) = 행렬곱 2.27(FP16 `gemvx` 1.30 + 32x32 GEMM 0.88 + 기타) + `mha_v1` 2.29 + fused 0.73 + KV 쓰기 0.40 + 기타 0.09.
  - v2 self-attention `mha_v1`은 첫 10 step과 마지막 10 step이 20.2 / 20.3us로 같다. 정적 shape라 KV 448칸 전체를 매번 계산한다. TRT-LLM `mmha`는 16.5 → 17.9us로 길이에 따라 는다.
  - v2 cross-attention `mha_v1`은 48us, grid 20(= head 수). E14의 fast-gpu-asr `decode_attention`과 같은 문제(블록이 적어 SM을 못 채움)다.
  - large-v2 때 주원인이던 FP32 GEMV는 v3 엔진에서 사라졌다. 같은 코드·옵션인데 TensorRT가 FP16 입력 GEMV tactic을 골랐다.
- **결과 (turbo)**: TRT-LLM FP16 GPU 0.71ms/토큰 중 샘플링 커널(0.14ms)과 기타 작은 커널이 0.20ms(28%)이고 CPU 대기가 0.23ms/토큰이다. v2는 GPU 0.82ms/토큰이지만 대기가 없어 E2E 117 vs 133ms로 앞선다.
- **TRT-LLM suppress 비용**: 같은 GPU(2)에서 연달아 재면 suppress 있음 540.9 / 545.0ms, 없음 536.3 / 540.0ms(KO)로 약 +5ms(1%). 결과는 `experiments/out/tensorrt_llm_large-v3-fp16-nosuppress.json`.
- **재현**: `profiling/README.md`

## 남은 일

- (large-v2) v2의 MatMul을 FP16으로 고정하고(`OBEY_PRECISION_CONSTRAINTS`), 인코더가 cross K를 미리 전치해서 출력하게 한다. 그러면 TRT-LLM과의 차이(+1.38ms/토큰)의 약 70%가 줄어들 것으로 예상하지만, 아직 측정하지 않았다. large-v3 엔진에서는 GEMV가 이미 FP16이다(E18).
- (large-v3) v2 attention: self-attention을 실제 길이까지만 보게 하고(동적 길이 또는 길이 구간별 엔진), cross-attention을 key 방향으로 나눠 블록 수를 늘린다. 아직 측정하지 않았다.
