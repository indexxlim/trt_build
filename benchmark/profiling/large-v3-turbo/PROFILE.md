# 프로파일링 결과: whisper-large-v3-turbo (한국어 샘플 E2E 1회, 124토큰)

생성: `benchmark/profiling/analyze.py`. 원본: `benchmark/profiling/large-v3-turbo/<tag>/` (`nsys.nsys-rep`는 Nsight Systems GUI로 열 수 있음, `cprofile.txt`).

- **nsys wall**: nsys 아래에서 잰 E2E 시간. 커널 launch마다 기록 비용이 붙어 실제보다 길다 (launch가 많을수록 더 부풀려짐).
- **GPU busy**: 이 구간에서 GPU 커널/복사가 실제로 돈 시간 (구간 합집합). **유휴%** = GPU가 CPU를 기다린 비율.
- **실제 E2E**: 프로파일러 없이 잰 KO E2E p50 (`results/`, 다른 날/다른 GPU 부하에서 측정). **실제 유휴 % ≈ 1 − GPU busy / 실제 E2E** (GPU 부하 차이로 대략적인 값).
- **커널/토큰**: 토큰 하나 만드는 데 띄운 GPU 커널 수.

| 백엔드 | 실제 E2E (ms) | GPU busy (ms) | 실제 유휴 % | nsys wall (ms) | 커널 수 | 커널/토큰 | 가장 큰 GPU 시간 | cProfile 상위 Python 함수 (자체 시간) |
|---|---|---|---|---|---|---|---|---|
| hf-fp16 | 449 | 134 | 70% | 658 | 15,597 | 126 | GEMM/GEMV 85ms (63%) | `{built-in method torch._C._nn.linear}` 115ms<br>`transformers/models/whisper/modeling_whisper.py:143(fo…` 39ms<br>`{built-in method torch.bmm}` 31ms |
| torchtrt-fp16 | 589 | 289 | 51% | 830 | 16,222 | 131 | GEMM/GEMV 211ms (73%) | `transformers/generation_logits_process.py:732(__call__)` 117ms<br>`{built-in method torch._C._nn.linear}` 109ms<br>`transformers/models/whisper/modeling_whisper.py:143(fo…` 40ms |
| nndf-nonkv-fp16 | 248 | 177 | 29% | 282 | 9,509 | 77 | GEMM/GEMV 116ms (63%) | `Whisper/trt.py:612(forward)` 157ms<br>`Whisper/trt.py:208(forward)` 41ms<br>`transformers/generation_utils.py:2085(greedy_search)` 21ms |
| nndf-port-kv-fp16 | 174 | 120 | 31% | 195 | 13,046 | 105 | GEMM/GEMV 57ms (47%) | `Whisper/trt_kv.py:316(generate)` 73ms<br>`Whisper/trt_kv.py:281(__call__)` 73ms<br>`{built-in method torch.tensor}` 14ms |
| nndf-port-kv-graph-fp16 | 117 | 116 | 1% | 121 | 13,956 | 113 | GEMM/GEMV 55ms (44%) | `{function Event.synchronize at 0x7f8a54509310}` 90ms<br>`{method 'copy_' of 'torch._C._TensorBase' objects}` 16ms<br>`torch/cuda/graphs.py:81(replay)` 4ms |
| ct2-float16 | 169 | 136 | 20% | 296 | 15,617 | 126 | GEMM/GEMV 74ms (54%) | `benchmark/ct2/bench.py:51(gen)` 168ms<br>`torch/cuda/__init__.py:944(synchronize)` 0ms<br>`benchmark/common.py:84(_sync)` 0ms |
| ct2-int8 | 220 | 180 | 18% | 377 | 20,671 | 167 | GEMM/GEMV 111ms (62%) | `benchmark/ct2/bench.py:51(gen)` 219ms<br>`{built-in method torch._C._cuda_synchronize}` 1ms<br>`torch/cuda/__init__.py:116(is_available)` 0ms |
| trtllm-fp16 | 133 | 104 | 21% | 147 (torch profiler) | 11,354 | 92 | GEMM/GEMV 45ms (43%) | `tensorrt_llm/runtime/model_runner_cpp.py:928(_initiali…` 131ms<br>`tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` 0ms<br>`{built-in method torch.tensor}` 0ms |
| trtllm-int8 | 136 | 109 | 20% | 154 (torch profiler) | 11,422 | 92 | GEMM/GEMV 47ms (44%) | `tensorrt_llm/runtime/model_runner_cpp.py:928(_initiali…` 134ms<br>`{built-in method torch.tensor}` 0ms<br>`tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` 0ms |

## TensorRT-LLM FP16 대비 차이 분해 (한국어 30초, 124토큰)

E2E = 인코더 + 디코더(GPU가 일한 시간) + 디코더(GPU가 CPU를 기다린 시간). Δ는 TensorRT-LLM FP16과의 차이(ms). 디코더 GPU 시간은 프로파일러 아래에서 잰 값이라 실제 E2E보다 약간 클 수 있다(이때 대기 = 0).

| 백엔드 | 실제 E2E | ΔE2E | 인코더 (Δ) | 디코더 GPU (Δ) | 디코더 대기 (Δ) | 디코더 GPU ms/토큰 | 커널/토큰 |
|---|---|---|---|---|---|---|---|
| hf-fp16 | 449 | +316 | 40 (+24) | 94 (+6) | 314 (+286) | 0.76 | 119 |
| torchtrt-fp16 | 589 | +456 | 198 (+182) | 91 (+2) | 300 (+272) | 0.73 | 119 |
| nndf-nonkv-fp16 | 248 | +116 | 42 (+26) | 135 (+47) | 71 (+43) | 1.09 | 73 |
| nndf-port-kv-fp16 | 174 | +41 | 15 (-1) | 105 (+17) | 53 (+25) | 0.85 | 103 |
| nndf-port-kv-graph-fp16 | 117 | -16 | 15 (-1) | 101 (+13) | 1 (-28) | 0.82 | 110 |
| ct2-float16 | 169 | +37 | 54 (+38) | 82 (-7) | 33 (+5) | 0.66 | 120 |
| ct2-int8 | 220 | +87 | 55 (+39) | 126 (+37) | 40 (+11) | 1.01 | 160 |
| trtllm-fp16 | 133 | +0 | 16 (+0) | 88 (+0) | 28 (+0) | 0.71 | 89 |
| trtllm-int8 | 136 | +3 | 17 (+1) | 91 (+3) | 27 (-1) | 0.74 | 89 |

디코더 GPU 시간을 토큰당(ms)으로, 커널 종류별로 나눈 값:

| 백엔드 | GEMM/GEMV | attention | TRT myelin (fused) | norm | softmax | elementwise/copy/etc | decode/sampling | memcpy/memset |
|---|---|---|---|---|---|---|---|---|
| hf-fp16 | 0.48 | 0.00 | 0.00 | 0.08 | 0.04 | 0.13 | 0.02 | 0.00 |
| torchtrt-fp16 | 0.47 | 0.00 | 0.00 | 0.07 | 0.04 | 0.12 | 0.02 | 0.00 |
| nndf-nonkv-fp16 | 0.68 | 0.28 | 0.10 | 0.00 | 0.00 | 0.05 | 0.02 | 0.02 |
| nndf-port-kv-fp16 | 0.38 | 0.22 | 0.22 | 0.00 | 0.00 | 0.01 | 0.02 | 0.01 |
| nndf-port-kv-graph-fp16 | 0.36 | 0.28 | 0.16 | 0.00 | 0.00 | 0.06 | 0.02 | 0.01 |
| ct2-float16 | 0.41 | 0.00 | 0.00 | 0.05 | 0.04 | 0.14 | 0.01 | 0.01 |
| ct2-int8 | 0.71 | 0.00 | 0.00 | 0.05 | 0.04 | 0.19 | 0.01 | 0.01 |
| trtllm-fp16 | 0.28 | 0.14 | 0.10 | 0.00 | 0.05 | 0.01 | 0.08 | 0.05 |
| trtllm-int8 | 0.30 | 0.14 | 0.10 | 0.00 | 0.05 | 0.02 | 0.09 | 0.05 |

## hf-fp16

[nsys] wall 657.9 ms · GPU busy 134.3 ms · 유휴 80% · 커널 15,597개 (126/토큰) · 커널 시간 합 134.3 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 84.6 | 63% |
| elementwise/copy/etc | 22.8 | 17% |
| softmax | 12.4 | 9% |
| norm | 10.3 | 8% |
| decode/sampling | 3.0 | 2% |
| memcpy/memset | 1.1 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 28.7 | 3,556 |
| `void gemv2T_kernel_val<int, int, __half, __half, __half, float, (int)128, (int)16, (int)4…` | 11.4 | 127 |
| `void at::native::<unnamed>::cunn_SoftMaxForward<(int)8, c10::Half, float, c10::Half, at::…` | 10.8 | 540 |
| `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::Half, float>(int, T2, const…` | 10.3 | 1,716 |
| `void cutlass::Kernel<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align2>(T…` | 9.3 | 32 |
| `ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_relu_f2f_stages_64x6_tn` | 7.0 | 508 |
| `ampere_fp16_s16816gemm_fp16_128x128_ldg8_relu_f2f_stages_32x5_tn` | 6.8 | 132 |
| `void at::native::<unnamed>::CatArrayBatchedCopy<c10::Half, unsigned int, (int)4, (int)128…` | 5.3 | 1,008 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 111.7 | 15,597 |
| `cudaMemcpyAsync` | 21.6 | 447 |
| `cudaStreamSynchronize` | 3.3 | 447 |
| `cudaMemsetAsync` | 1.6 | 264 |
| `cuCtxSynchronize` | 0.0 | 1 |
| `cudaEventRecord` | 0.0 | 2 |

cProfile wall 479.8 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `{built-in method torch._C._nn.linear}` | 115.0 | 4391 |
| `transformers/models/whisper/modeling_whisper.py:143(forward)` | 39.0 | 1048 |
| `{built-in method torch.bmm}` | 31.0 | 2096 |
| `transformers/models/whisper/modeling_whisper.py:354(forward)` | 31.0 | 508 |
| `{built-in method torch.layer_norm}` | 30.0 | 1716 |
| `transformers/models/whisper/modeling_whisper.py:275(forward)` | 25.0 | 32 |
| `{method 'view' of 'torch._C._TensorBase' objects}` | 17.0 | 6455 |
| `torch/nn/modules/module.py:1494(_call_impl)` | 16.0 | 8873/128 |
| `transformers/generation_utils.py:2085(greedy_search)` | 16.0 | 1 |
| `{built-in method torch.cat}` | 15.0 | 1135 |
| `transformers/generation_logits_process.py:732(__call__)` | 11.0 | 127 |
| `{method 'softmax' of 'torch._C._TensorBase' objects}` | 10.0 | 1048 |

## torchtrt-fp16

[nsys] wall 829.7 ms · GPU busy 288.6 ms · 유휴 65% · 커널 16,222개 (131/토큰) · 커널 시간 합 288.6 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 211.0 | 73% |
| elementwise/copy/etc | 59.0 | 20% |
| norm | 9.2 | 3% |
| softmax | 4.9 | 2% |
| decode/sampling | 2.9 | 1% |
| memcpy/memset | 1.6 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `ampere_sgemm_128x64_tn` | 72.2 | 160 |
| `ampere_sgemm_32x128_tn` | 41.7 | 32 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 27.5 | 3,556 |
| `ampere_sgemm_128x128_nn` | 27.0 | 32 |
| `ampere_sgemm_128x128_tn` | 11.9 | 32 |
| `void gemv2T_kernel_val<int, int, __half, __half, __half, float, (int)128, (int)16, (int)4…` | 11.2 | 127 |
| `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::Half, float>(int, T2, const…` | 9.2 | 1,651 |
| `void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl<at…` | 7.7 | 32 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 119.4 | 15,774 |
| `cudaStreamSynchronize` | 109.5 | 383 |
| `cudaMemcpyAsync` | 6.0 | 447 |
| `cuLaunchKernel` | 4.2 | 448 |
| `cudaMemsetAsync` | 0.8 | 136 |
| `cudaMemcpy2DAsync` | 0.6 | 64 |

cProfile wall 639.0 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `transformers/generation_logits_process.py:732(__call__)` | 117.0 | 127 |
| `{built-in method torch._C._nn.linear}` | 109.0 | 4199 |
| `transformers/models/whisper/modeling_whisper.py:143(forward)` | 40.0 | 1016 |
| `transformers/models/whisper/modeling_whisper.py:354(forward)` | 33.0 | 508 |
| `{built-in method torch.bmm}` | 32.0 | 2032 |
| `{built-in method torch.layer_norm}` | 27.0 | 1651 |
| `torch_tensorrt/fx/trt_module.py:129(forward)` | 26.0 | 224 |
| `{method 'view' of 'torch._C._TensorBase' objects}` | 17.0 | 6231 |
| `torch/nn/modules/module.py:1494(_call_impl)` | 17.0 | 8744/128 |
| `transformers/generation_utils.py:2085(greedy_search)` | 17.0 | 1 |
| `{built-in method torch.cat}` | 15.0 | 1135 |
| `{method 'softmax' of 'torch._C._TensorBase' objects}` | 12.0 | 1016 |

## nndf-nonkv-fp16

[nsys] wall 281.7 ms · GPU busy 177.2 ms · 유휴 37% · 커널 9,509개 (77/토큰) · 커널 시간 합 184.6 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 116.5 | 63% |
| attention | 34.6 | 19% |
| TRT myelin (fused) | 21.6 | 12% |
| elementwise/copy/etc | 6.2 | 3% |
| memcpy/memset | 3.3 | 2% |
| decode/sampling | 2.4 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize192x128x32_stage4_warpsize4x2x1_tensor16x8x…` | 24.8 | 254 |
| `sm80_xmma_gemm_f32f32_tf32f32_f32_tn_n_tilesize128x128x16_stage4_warpsize2x2x1_tensor16x8…` | 17.8 | 96 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_relu_stages_64x5_nn_v1` | 14.8 | 1,524 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize64x128x32_stage5_warpsize2x2x1_tensor16x8x1…` | 12.5 | 762 |
| `trt_ampere_h16816gemm_128x64_ldg8_relu_stages_32x6_nn_v1` | 11.9 | 508 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize128x128x32_stage4_warpsize2x2x1_tensor16x8x…` | 11.4 | 127 |
| `sm80_xmma_gemm_f32f32_tf32f32_f32_tn_n_tilesize64x128x16_stage4_warpsize2x2x1_tensor16x8x…` | 8.5 | 96 |
| `mha_v2_6` | 8.0 | 127 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaStreamSynchronize` | 102.4 | 511 |
| `cudaLaunchKernel` | 27.3 | 4,581 |
| `cuLaunchKernel` | 16.2 | 3,432 |
| `cuLaunchKernelEx` | 7.0 | 1,496 |
| `cudaMemcpyAsync` | 4.8 | 387 |
| `cudaMemsetAsync` | 2.8 | 604 |

cProfile wall 263.0 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `Whisper/trt.py:612(forward)` | 157.0 | 127 |
| `Whisper/trt.py:208(forward)` | 41.0 | 1 |
| `transformers/generation_utils.py:2085(greedy_search)` | 21.0 | 1 |
| `transformers/generation_logits_process.py:732(__call__)` | 11.0 | 127 |
| `/home/klcube/anaconda3/envs/trt86/lib/python3.8/inspect.py:2124(_signature_from_function)` | 3.0 | 381 |
| `{built-in method torch.argmax}` | 2.0 | 127 |
| `{built-in method torch.cat}` | 2.0 | 127 |
| `/home/klcube/anaconda3/envs/trt86/lib/python3.8/inspect.py:2772(__init__)` | 2.0 | 762 |
| `/home/klcube/anaconda3/envs/trt86/lib/python3.8/inspect.py:2218(_signature_from_callable)` | 2.0 | 762/381 |
| `{built-in method torch.rsub}` | 2.0 | 127 |
| `{method 'long' of 'torch._C._TensorBase' objects}` | 2.0 | 127 |
| `{method 'max' of 'torch._C._TensorBase' objects}` | 2.0 | 127 |

## nndf-port-kv-fp16

[nsys] wall 194.8 ms · GPU busy 120.5 ms · 유휴 38% · 커널 13,046개 (105/토큰) · 커널 시간 합 121.4 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 56.7 | 47% |
| attention | 32.2 | 27% |
| TRT myelin (fused) | 27.8 | 23% |
| decode/sampling | 2.3 | 2% |
| elementwise/copy/etc | 1.3 | 1% |
| memcpy/memset | 1.2 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize32x32x64_stage6_warpsize2x2x1_tensor16x8x16…` | 30.1 | 2,976 |
| `trt_ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_nn_v1` | 10.3 | 124 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_relu_stages_64x5_tn_v1` | 6.9 | 496 |
| `mha_v2_0` | 6.3 | 125 |
| `mha_v2_4` | 6.3 | 125 |
| `mha_v2_6` | 6.3 | 125 |
| `mha_v2_2` | 6.3 | 125 |
| `sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize160x128x32_stage4_warpsize2x2x1_tensor16x8x…` | 4.7 | 96 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaStreamSynchronize` | 41.0 | 250 |
| `cuLaunchKernel` | 39.0 | 8,662 |
| `cuLaunchKernelEx` | 14.3 | 3,140 |
| `cudaLaunchKernel` | 8.3 | 1,244 |
| `cudaMemcpyAsync` | 4.8 | 250 |
| `cuStreamWaitEvent` | 3.4 | 4,216 |

cProfile wall 175.4 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `Whisper/trt_kv.py:316(generate)` | 73.0 | 1 |
| `Whisper/trt_kv.py:281(__call__)` | 73.0 | 125 |
| `{built-in method torch.tensor}` | 14.0 | 1 |
| `{method 'item' of 'torch._C._TensorBase' objects}` | 4.0 | 124 |
| `{built-in method torch.empty}` | 2.0 | 376 |
| `{method 'argmax' of 'torch._C._TensorBase' objects}` | 2.0 | 124 |
| `{method 'to' of 'torch._C._TensorBase' objects}` | 1.0 | 123 |
| `{method 'view' of 'torch._C._TensorBase' objects}` | 1.0 | 123 |
| `Whisper/trt_kv.py:278(_address)` | 0.0 | 995 |
| `torch/cuda/__init__.py:704(current_stream)` | 0.0 | 125 |
| `torch/_tensor.py:904(__len__)` | 0.0 | 125 |
| `{method 'numel' of 'torch._C._TensorBase' objects}` | 0.0 | 995 |

## nndf-port-kv-graph-fp16

[nsys] wall 120.7 ms · GPU busy 116.2 ms · 유휴 4% · 커널 13,956개 (113/토큰) · 커널 시간 합 125.0 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 54.6 | 44% |
| attention | 39.0 | 31% |
| TRT myelin (fused) | 20.8 | 17% |
| elementwise/copy/etc | 7.4 | 6% |
| decode/sampling | 2.3 | 2% |
| memcpy/memset | 1.0 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `sm50_xmma_cublas_gemvx_f16f16_f32_f32_tn_n_int32_unit_n_launch_param4x32x32_strided_unit_…` | 20.6 | 2,580 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_stages_64x5_nn_v1` | 10.5 | 129 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize32x32x64_stage6_warpsize2x2x1_tensor16x8x16…` | 6.8 | 516 |
| `mha_v1_6` | 6.4 | 129 |
| `mha_v1_4` | 6.3 | 129 |
| `mha_v1_2` | 6.2 | 129 |
| `mha_v1_0` | 6.2 | 129 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize32x32x64_stage6_warpsize2x2x1_tensor16x8x16…` | 5.5 | 387 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaEventSynchronize` | 77.2 | 127 |
| `cudaStreamSynchronize` | 14.8 | 3 |
| `cudaGraphLaunch_v10000` | 14.7 | 129 |
| `cudaLaunchKernel` | 1.9 | 270 |
| `cudaMemcpyAsync` | 1.0 | 134 |
| `cuLaunchKernelEx` | 0.7 | 164 |

cProfile wall 116.7 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `{function Event.synchronize at 0x7f8a54509310}` | 90.0 | 127 |
| `{method 'copy_' of 'torch._C._TensorBase' objects}` | 16.0 | 133 |
| `torch/cuda/graphs.py:81(replay)` | 4.0 | 129 |
| `Whisper/trt_kv.py:550(generate)` | 2.0 | 1 |
| `{function Stream.synchronize at 0x7f8a54500c10}` | 2.0 | 1 |
| `Whisper/trt_kv.py:281(__call__)` | 1.0 | 1 |
| `torch/cuda/__init__.py:704(current_stream)` | 0.0 | 131 |
| `torch/cuda/_utils.py:7(_get_device_index)` | 0.0 | 133 |
| `{function Event.record at 0x7f8a545090d0}` | 0.0 | 129 |
| `torch/cuda/streams.py:173(record)` | 0.0 | 129 |
| `torch/_utils.py:692(_get_device_index)` | 0.0 | 133 |
| `torch/cuda/streams.py:31(__new__)` | 0.0 | 131 |

## ct2-float16

[nsys] wall 296.1 ms · GPU busy 136.0 ms · 유휴 54% · 커널 15,617개 (126/토큰) · 커널 시간 합 136.0 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 73.7 | 54% |
| softmax | 27.4 | 20% |
| elementwise/copy/etc | 24.6 | 18% |
| norm | 7.7 | 6% |
| memcpy/memset | 1.4 | 1% |
| decode/sampling | 1.1 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void at::native::cunn_SoftMaxForward<__half, float, __half, unsigned int, int, at::native…` | 27.4 | 1,032 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 17.6 | 1,984 |
| `void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_64x6_tn_align8>(T…` | 11.0 | 992 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 10.0 | 128 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align2>(…` | 9.3 | 36 |
| `void at::native::LayerNormForwardCUDAKernel<__half, unsigned int>(T2, float, const T1 *, …` | 7.7 | 1,689 |
| `ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_tn` | 7.2 | 100 |
| `void cub::CUB_200700_530_600_610_700_750_800_860_NS::detail::for_each::static_kernel<cub:…` | 5.0 | 1,564 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 71.5 | 13,860 |
| `cudaMemcpyAsync` | 54.9 | 749 |
| `cudaFreeAsync_v11020` | 11.2 | 8,094 |
| `cudaMallocAsync_v11020` | 10.9 | 8,094 |
| `cuLaunchKernel` | 8.8 | 1,757 |
| `cudaStreamSynchronize` | 1.6 | 1 |

cProfile wall 168.0 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `benchmark/ct2/bench.py:51(gen)` | 168.0 | 1 |
| `torch/cuda/__init__.py:944(synchronize)` | 0.0 | 1 |
| `benchmark/common.py:84(_sync)` | 0.0 | 1 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:675(__getitem__)` | 0.0 | 2 |
| `torch/cuda/__init__.py:439(__init__)` | 0.0 | 1 |
| `torch/cuda/_utils.py:9(_get_device_index)` | 0.0 | 1 |
| `torch/cuda/__init__.py:116(is_available)` | 0.0 | 2 |
| `{built-in method torch._C._cuda_synchronize}` | 0.0 | 1 |
| `torch/cuda/__init__.py:107(_is_compiled)` | 0.0 | 2 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:755(encode)` | 0.0 | 2 |
| `torch/cuda/__init__.py:289(_lazy_init)` | 0.0 | 2 |
| `torch/cuda/__init__.py:938(current_device)` | 0.0 | 1 |

## ct2-int8

[nsys] wall 376.9 ms · GPU busy 180.4 ms · 유휴 52% · 커널 20,671개 (167/토큰) · 커널 시간 합 180.4 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 111.3 | 62% |
| elementwise/copy/etc | 31.7 | 18% |
| softmax | 27.4 | 15% |
| norm | 7.6 | 4% |
| memcpy/memset | 1.2 | 1% |
| decode/sampling | 1.1 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void gemmSN_kernel_int32<(int)256, (int)32, (int)4, (int)8, (int)8, (int)1, (bool)1, (int…` | 60.8 | 3,100 |
| `void at::native::cunn_SoftMaxForward<__half, float, __half, unsigned int, int, at::native…` | 27.4 | 1,032 |
| `void ctranslate2::ops::quantize_kernel<__half>(const T1 *, unsigned int, float *, signed …` | 14.8 | 3,256 |
| `void ctranslate2::ops::dequantize_gemm_output_kernel<thrust::THRUST_200700_530_600_610_70…` | 13.4 | 2,724 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_32x32_32x1_tn_align2>(…` | 9.3 | 36 |
| `void at::native::LayerNormForwardCUDAKernel<__half, unsigned int>(T2, float, const T1 *, …` | 7.6 | 1,689 |
| `void cub::CUB_200700_530_600_610_700_750_800_860_NS::detail::for_each::static_kernel<cub:…` | 5.0 | 1,984 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 4.6 | 496 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 100.8 | 19,806 |
| `cudaMemcpyAsync` | 63.4 | 750 |
| `cudaMallocAsync_v11020` | 23.1 | 18,112 |
| `cudaFreeAsync_v11020` | 22.9 | 18,112 |
| `cuLaunchKernel` | 4.5 | 865 |
| `cudaStreamSynchronize` | 2.4 | 1 |

cProfile wall 219.7 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `benchmark/ct2/bench.py:51(gen)` | 219.0 | 1 |
| `{built-in method torch._C._cuda_synchronize}` | 1.0 | 1 |
| `torch/cuda/__init__.py:116(is_available)` | 0.0 | 2 |
| `torch/cuda/__init__.py:944(synchronize)` | 0.0 | 1 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:675(__getitem__)` | 0.0 | 2 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:755(encode)` | 0.0 | 2 |
| `torch/cuda/__init__.py:107(_is_compiled)` | 0.0 | 2 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/_collections_abc.py:821(get)` | 0.0 | 2 |
| `torch/cuda/_utils.py:9(_get_device_index)` | 0.0 | 1 |
| `benchmark/common.py:84(_sync)` | 0.0 | 1 |
| `torch/_utils.py:733(_get_device_attr)` | 0.0 | 1 |
| `{built-in method torch._C._cuda_getDevice}` | 0.0 | 1 |

## trtllm-fp16

[torchprof] wall 147.4 ms · GPU busy 104.5 ms · 유휴 29% · 커널 11,354개 (92/토큰) · 커널 시간 합 104.5 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 44.8 | 43% |
| attention | 22.1 | 21% |
| TRT myelin (fused) | 13.1 | 13% |
| decode/sampling | 10.4 | 10% |
| memcpy/memset | 6.2 | 6% |
| softmax | 5.9 | 6% |
| elementwise/copy/etc | 1.9 | 2% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void tensorrt_llm::_v1::kernels::cuda_core_gemm::cudaCoreGemm<__half, __half, 1, 2, 128>(…` | 34.3 | 3,076 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 10.8 | 492 |
| `void tensorrt_llm::_v1::kernels::batchApplyPenalty<__half>(__half const* const*, __half*,…` | 7.7 | 124 |
| `__myl_AddAddCastMeanSubMulMeanAddSqrtDivMulCastMulAdd_0x823596fab576cdfadeae72956e9676f0_…` | 6.4 | 1,353 |
| `void tensorrt_llm::_v1::kernels::addBiasSoftMax<__half>(__half*, __half**, __half*, float…` | 5.9 | 124 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 5.7 | 492 |
| `fmha_v2_flash_attention_fp16_128_128_S_qkv_64_sm80_kernel_nl_tiled` | 5.0 | 32 |
| `sm80_xmma_gemm_f16f16_f16f32_f32_nn_n_tilesize96x128x32_stage4_warpsize2x2x1_tensor16x8x1…` | 4.2 | 62 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaEventSynchronize` | 97.1 | 310 |
| `cudaLaunchKernelExC` | 45.7 | 10,234 |
| `cuLaunchKernel` | 33.6 | 8,282 |
| `cudaMemcpyAsync` | 28.7 | 6,241 |
| `cudaLaunchKernel` | 12.2 | 2,563 |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | 5.6 | 6,143 |

cProfile wall 131.4 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `tensorrt_llm/runtime/model_runner_cpp.py:928(_initialize_and_fill_output)` | 131.0 | 1 |
| `tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` | 0.0 | 1 |
| `{built-in method torch.tensor}` | 0.0 | 3 |
| `tensorrt_llm/runtime/model_runner_cpp.py:1024(_fill_output)` | 0.0 | 1 |
| `{built-in method torch.floor_divide}` | 0.0 | 1 |
| `benchmark/trtllm/bench.py:52(gen)` | 0.0 | 1 |
| `{method 'disable' of '_lsprof.Profiler' objects}` | 0.0 | 1 |
| `{method 'unbind' of 'torch._C.TensorBase' objects}` | 0.0 | 2 |
| `torch/utils/_contextlib.py:158(__new__)` | 0.0 | 1 |
| `torch/_tensor.py:1161(__iter__)` | 0.0 | 2 |
| `{built-in method torch._C._cuda_synchronize}` | 0.0 | 2 |
| `torch/cuda/__init__.py:1073(synchronize)` | 0.0 | 2 |

## trtllm-int8

[torchprof] wall 153.9 ms · GPU busy 108.5 ms · 유휴 29% · 커널 11,422개 (92/토큰) · 커널 시간 합 108.6 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 47.3 | 44% |
| attention | 22.1 | 20% |
| TRT myelin (fused) | 14.1 | 13% |
| decode/sampling | 10.7 | 10% |
| memcpy/memset | 6.4 | 6% |
| softmax | 5.9 | 5% |
| elementwise/copy/etc | 2.0 | 2% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void tensorrt_llm::_v1::kernels::weight_only::kernel<tensorrt_llm::_v1::kernels::weight_o…` | 26.3 | 2,952 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 10.9 | 492 |
| `void tensorrt_llm::_v1::kernels::cuda_core_gemm::cudaCoreGemm<__half, __half, 1, 2, 128>(…` | 10.3 | 124 |
| `void tensorrt_llm::_v1::kernels::batchApplyPenalty<__half>(__half const* const*, __half*,…` | 8.1 | 124 |
| `_ZN7cutlass6KernelINS_4gemm6kernel11GemmFpAIntBINS1_11threadblock15DqMmaMultistageINS1_9G…` | 7.2 | 100 |
| `__myl_AddAddCastMeanSubMulMeanAddSqrtDivMulCastMulAdd_0x823596fab576cdfadeae72956e9676f0_…` | 6.3 | 1,353 |
| `void tensorrt_llm::_v1::kernels::addBiasSoftMax<__half>(__half*, __half**, __half*, float…` | 5.9 | 124 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 5.7 | 492 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaEventSynchronize` | 91.6 | 295 |
| `cudaLaunchKernel` | 49.0 | 9,867 |
| `cuLaunchKernel` | 38.0 | 8,099 |
| `cudaMemcpyAsync` | 28.5 | 5,941 |
| `cudaLaunchKernelExC` | 13.5 | 2,649 |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | 5.3 | 5,855 |

cProfile wall 134.4 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `tensorrt_llm/runtime/model_runner_cpp.py:928(_initialize_and_fill_output)` | 134.0 | 1 |
| `{built-in method torch.tensor}` | 0.0 | 3 |
| `tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` | 0.0 | 1 |
| `tensorrt_llm/runtime/model_runner_cpp.py:1024(_fill_output)` | 0.0 | 1 |
| `{built-in method torch.floor_divide}` | 0.0 | 1 |
| `benchmark/trtllm/bench.py:52(gen)` | 0.0 | 1 |
| `{method 'disable' of '_lsprof.Profiler' objects}` | 0.0 | 1 |
| `{method 'unbind' of 'torch._C.TensorBase' objects}` | 0.0 | 2 |
| `{built-in method torch._C._cuda_synchronize}` | 0.0 | 2 |
| `torch/_tensor.py:1161(__iter__)` | 0.0 | 2 |
| `torch/utils/_contextlib.py:158(__new__)` | 0.0 | 1 |
| `torch/cuda/__init__.py:1073(synchronize)` | 0.0 | 2 |
