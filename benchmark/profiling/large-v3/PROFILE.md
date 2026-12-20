# 프로파일링 결과: whisper-large-v3 (한국어 샘플 E2E 1회, 124토큰)

생성: `benchmark/profiling/analyze.py`. 원본: `benchmark/profiling/large-v3/<tag>/` (`nsys.nsys-rep`는 Nsight Systems GUI로 열 수 있음, `cprofile.txt`).

- **nsys wall**: nsys 아래에서 잰 E2E 시간. 커널 launch마다 기록 비용이 붙어 실제보다 길다 (launch가 많을수록 더 부풀려짐).
- **GPU busy**: 이 구간에서 GPU 커널/복사가 실제로 돈 시간 (구간 합집합). **유휴%** = GPU가 CPU를 기다린 비율.
- **실제 E2E**: 프로파일러 없이 잰 KO E2E p50 (`results/`, 다른 날/다른 GPU 부하에서 측정). **실제 유휴 % ≈ 1 − GPU busy / 실제 E2E** (GPU 부하 차이로 대략적인 값).
- **커널/토큰**: 토큰 하나 만드는 데 띄운 GPU 커널 수.

| 백엔드 | 실제 E2E (ms) | GPU busy (ms) | 실제 유휴 % | nsys wall (ms) | 커널 수 | 커널/토큰 | 가장 큰 GPU 시간 | cProfile 상위 Python 함수 (자체 시간) |
|---|---|---|---|---|---|---|---|---|
| hf-fp16 | 2644 | 749 | 72% | 4325 | 104,553 | 843 | GEMM/GEMV 479ms (64%) | `{built-in method torch._C._nn.linear}` 840ms<br>`transformers/models/whisper/modeling_whisper.py:143(fo…` 305ms<br>`transformers/models/whisper/modeling_whisper.py:354(fo…` 249ms |
| torchtrt-fp16 | 2849 | 874 | 69% | 4491 | 105,178 | 848 | GEMM/GEMV 597ms (68%) | `{built-in method torch._C._nn.linear}` 850ms<br>`transformers/models/whisper/modeling_whisper.py:143(fo…` 309ms<br>`transformers/models/whisper/modeling_whisper.py:354(fo…` 256ms |
| nndf-nonkv-fp16 | 1100 | 971 | 12% | 1181 | 55,737 | 449 | GEMM/GEMV 582ms (60%) | `Whisper/trt.py:612(forward)` 1008ms<br>`Whisper/trt.py:208(forward)` 41ms<br>`transformers/generation_utils.py:2085(greedy_search)` 16ms |
| nndf-port-kv-fp16 | 1050 | 745 | 29% | 1145 | 92,959 | 750 | GEMM/GEMV 316ms (42%) | `Whisper/trt_kv.py:316(generate)` 532ms<br>`Whisper/trt_kv.py:281(__call__)` 474ms<br>`{built-in method torch.tensor}` 16ms |
| nndf-port-kv-graph-fp16 | 655 | 664 | 0% | 675 | 79,029 | 637 | GEMM/GEMV 292ms (40%) | `{function Event.synchronize at 0x7fd8fd1c7310}` 617ms<br>`{method 'copy_' of 'torch._C._TensorBase' objects}` 18ms<br>`{function Stream.synchronize at 0x7fd9026f0c10}` 10ms |
| ct2-float16 | 800 | 618 | 23% | 1818 | 113,869 | 918 | GEMM/GEMV 361ms (58%) | `benchmark/ct2/bench.py:51(gen)` 785ms<br>`{built-in method torch._C._cuda_synchronize}` 1ms<br>`{built-in method torch._C._cuda_getDevice}` 0ms |
| ct2-int8 | 1109 | 894 | 19% | 2368 | 150,339 | 1212 | GEMM/GEMV 591ms (66%) | `benchmark/ct2/bench.py:51(gen)` 1109ms<br>`{built-in method torch._C._cuda_synchronize}` 1ms<br>`/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:6…` 0ms |
| trtllm-fp16 | 572 | 470 | 18% | 615 (torch profiler) | 60,130 | 485 | GEMM/GEMV 216ms (46%) | `tensorrt_llm/runtime/model_runner_cpp.py:928(_initiali…` 542ms<br>`tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` 0ms<br>`{built-in method torch.tensor}` 0ms |
| trtllm-int8 | 566 | 489 | 14% | 642 (torch profiler) | 60,226 | 486 | GEMM/GEMV 234ms (48%) | `tensorrt_llm/runtime/model_runner_cpp.py:928(_initiali…` 561ms<br>`tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` 0ms<br>`{built-in method torch.tensor}` 0ms |

## TensorRT-LLM FP16 대비 차이 분해 (한국어 30초, 124토큰)

E2E = 인코더 + 디코더(GPU가 일한 시간) + 디코더(GPU가 CPU를 기다린 시간). Δ는 TensorRT-LLM FP16과의 차이(ms). 디코더 GPU 시간은 프로파일러 아래에서 잰 값이라 실제 E2E보다 약간 클 수 있다(이때 대기 = 0).

| 백엔드 | 실제 E2E | ΔE2E | 인코더 (Δ) | 디코더 GPU (Δ) | 디코더 대기 (Δ) | 디코더 GPU ms/토큰 | 커널/토큰 |
|---|---|---|---|---|---|---|---|
| hf-fp16 | 2644 | +2072 | 49 (+32) | 701 (+246) | 1895 (+1793) | 5.65 | 836 |
| torchtrt-fp16 | 2849 | +2277 | 225 (+209) | 650 (+196) | 1975 (+1873) | 5.24 | 836 |
| nndf-nonkv-fp16 | 1100 | +528 | 42 (+26) | 929 (+475) | 130 (+28) | 7.49 | 447 |
| nndf-port-kv-fp16 | 1050 | +478 | 18 (+1) | 728 (+274) | 305 (+203) | 5.87 | 746 |
| nndf-port-kv-graph-fp16 | 655 | +83 | 18 (+2) | 646 (+192) | 0 (-102) | 5.21 | 634 |
| ct2-float16 | 800 | +228 | 62 (+46) | 556 (+102) | 181 (+80) | 4.48 | 904 |
| ct2-int8 | 1109 | +537 | 55 (+39) | 839 (+385) | 215 (+113) | 6.77 | 1206 |
| trtllm-fp16 | 572 | +0 | 16 (+0) | 454 (+0) | 102 (+0) | 3.66 | 482 |
| trtllm-int8 | 566 | -6 | 17 (+1) | 472 (+18) | 77 (-25) | 3.80 | 483 |

디코더 GPU 시간을 토큰당(ms)으로, 커널 종류별로 나눈 값:

| 백엔드 | GEMM/GEMV | attention | TRT myelin (fused) | norm | softmax | elementwise/copy/etc | decode/sampling | memcpy/memset |
|---|---|---|---|---|---|---|---|---|
| hf-fp16 | 3.62 | 0.00 | 0.00 | 0.67 | 0.39 | 0.94 | 0.03 | 0.01 |
| torchtrt-fp16 | 3.39 | 0.00 | 0.00 | 0.61 | 0.35 | 0.86 | 0.03 | 0.01 |
| nndf-nonkv-fp16 | 4.43 | 2.22 | 0.69 | 0.00 | 0.00 | 0.05 | 0.02 | 0.09 |
| nndf-port-kv-fp16 | 2.46 | 1.78 | 1.59 | 0.00 | 0.00 | 0.01 | 0.02 | 0.07 |
| nndf-port-kv-graph-fp16 | 2.27 | 2.29 | 1.12 | 0.00 | 0.00 | 0.06 | 0.02 | 0.01 |
| ct2-float16 | 2.68 | 0.00 | 0.00 | 0.41 | 0.30 | 1.07 | 0.01 | 0.01 |
| ct2-int8 | 4.58 | 0.00 | 0.00 | 0.41 | 0.30 | 1.45 | 0.01 | 0.01 |
| trtllm-fp16 | 1.66 | 1.12 | 0.69 | 0.00 | 0.05 | 0.02 | 0.08 | 0.05 |
| trtllm-int8 | 1.81 | 1.11 | 0.69 | 0.00 | 0.05 | 0.02 | 0.08 | 0.05 |

## hf-fp16

[nsys] wall 4325.2 ms · GPU busy 749.1 ms · 유휴 83% · 커널 104,553개 (843/토큰) · 커널 시간 합 749.1 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 479.2 | 64% |
| elementwise/copy/etc | 124.9 | 17% |
| norm | 83.6 | 11% |
| softmax | 56.6 | 8% |
| decode/sampling | 3.5 | 0% |
| memcpy/memset | 1.3 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 257.7 | 28,448 |
| `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::Half, float>(int, T2, const…` | 83.6 | 12,384 |
| `ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_relu_f2f_stages_64x6_tn` | 60.3 | 4,064 |
| `void at::native::<unnamed>::CatArrayBatchedCopy<c10::Half, unsigned int, (int)4, (int)128…` | 48.6 | 8,064 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 43.9 | 4,064 |
| `void cutlass::Kernel<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_64x1_tn_align2>(T…` | 42.8 | 5,312 |
| `void at::native::<unnamed>::cunn_SoftMaxForward<(int)8, c10::Half, float, c10::Half, at::…` | 42.2 | 4,096 |
| `void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<c10::H…` | 31.3 | 12,319 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 754.0 | 104,553 |
| `cudaMemcpyAsync` | 29.0 | 447 |
| `cudaStreamSynchronize` | 3.6 | 447 |
| `cudaMemsetAsync` | 2.0 | 320 |
| `cudaDeviceSynchronize` | 0.1 | 1 |
| `cuCtxSynchronize` | 0.1 | 1 |

cProfile wall 2935.4 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `{built-in method torch._C._nn.linear}` | 840.0 | 32895 |
| `transformers/models/whisper/modeling_whisper.py:143(forward)` | 305.0 | 8160 |
| `transformers/models/whisper/modeling_whisper.py:354(forward)` | 249.0 | 4064 |
| `{built-in method torch.bmm}` | 246.0 | 16320 |
| `{built-in method torch.layer_norm}` | 201.0 | 12384 |
| `{method 'view' of 'torch._C._TensorBase' objects}` | 133.0 | 49183 |
| `torch/nn/modules/module.py:1494(_call_impl)` | 113.0 | 62269/128 |
| `{built-in method torch.cat}` | 104.0 | 8191 |
| `{method 'softmax' of 'torch._C._TensorBase' objects}` | 78.0 | 8160 |
| `{method 'transpose' of 'torch._C._TensorBase' objects}` | 73.0 | 32736 |
| `torch/nn/modules/module.py:1601(__getattr__)` | 64.0 | 148994 |
| `torch/nn/functional.py:1235(dropout)` | 58.0 | 24640 |

## torchtrt-fp16

[nsys] wall 4491.5 ms · GPU busy 874.3 ms · 유휴 81% · 커널 105,178개 (848/토큰) · 커널 시간 합 874.3 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 596.8 | 68% |
| elementwise/copy/etc | 152.6 | 17% |
| norm | 76.0 | 9% |
| softmax | 43.8 | 5% |
| decode/sampling | 3.2 | 0% |
| memcpy/memset | 2.0 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 240.8 | 28,448 |
| `ampere_sgemm_128x64_tn` | 83.6 | 160 |
| `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::Half, float>(int, T2, const…` | 76.0 | 12,319 |
| `ampere_fp16_s16816gemm_fp16_64x64_sliced1x2_ldg8_relu_f2f_stages_64x6_tn` | 57.7 | 4,064 |
| `ampere_sgemm_32x128_tn` | 48.0 | 32 |
| `void at::native::<unnamed>::CatArrayBatchedCopy<c10::Half, unsigned int, (int)4, (int)128…` | 44.5 | 8,064 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 40.8 | 4,064 |
| `void cutlass::Kernel<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_64x1_tn_align2>(T…` | 39.6 | 5,312 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 855.2 | 104,730 |
| `cudaStreamSynchronize` | 20.9 | 383 |
| `cuLaunchKernel` | 6.8 | 448 |
| `cudaMemsetAsync` | 6.6 | 192 |
| `cudaMemcpyAsync` | 6.4 | 447 |
| `cudaMemcpy2DAsync` | 0.6 | 64 |

cProfile wall 3056.9 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `{built-in method torch._C._nn.linear}` | 850.0 | 32703 |
| `transformers/models/whisper/modeling_whisper.py:143(forward)` | 309.0 | 8128 |
| `transformers/models/whisper/modeling_whisper.py:354(forward)` | 256.0 | 4064 |
| `{built-in method torch.bmm}` | 253.0 | 16256 |
| `{built-in method torch.layer_norm}` | 208.0 | 12319 |
| `{method 'view' of 'torch._C._TensorBase' objects}` | 131.0 | 48959 |
| `torch/nn/modules/module.py:1494(_call_impl)` | 112.0 | 62140/128 |
| `{built-in method torch.cat}` | 102.0 | 8191 |
| `{method 'softmax' of 'torch._C._TensorBase' objects}` | 85.0 | 8128 |
| `{method 'transpose' of 'torch._C._TensorBase' objects}` | 71.0 | 32576 |
| `torch/nn/modules/module.py:1601(__getattr__)` | 64.0 | 148376 |
| `torch/nn/functional.py:1235(dropout)` | 56.0 | 24511 |

## nndf-nonkv-fp16

[nsys] wall 1180.9 ms · GPU busy 970.6 ms · 유휴 18% · 커널 55,737개 (449/토큰) · 커널 시간 합 970.6 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 581.8 | 60% |
| attention | 275.0 | 28% |
| TRT myelin (fused) | 94.4 | 10% |
| memcpy/memset | 11.0 | 1% |
| elementwise/copy/etc | 6.0 | 1% |
| decode/sampling | 2.4 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize128x128x32_stage4_warpsize2x2x1_tensor16x8x…` | 168.4 | 381 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_relu_stages_64x5_nn_v1` | 116.9 | 12,192 |
| `trt_ampere_h16816gemm_128x64_ldg8_relu_stages_32x6_nn_v1` | 94.4 | 4,064 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize128x64x64_stage3_warpsize2x2x1_tensor16x8x1…` | 68.9 | 4,064 |
| `trt_ampere_h16816gemm_128x64_ldg8_relu_stages_64x3_nn_v1` | 64.8 | 4,064 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_stages_64x5_tn_v1` | 36.8 | 4,064 |
| `sm80_xmma_gemm_f32f32_tf32f32_f32_tn_n_tilesize128x128x16_stage4_warpsize2x2x1_tensor16x8…` | 17.8 | 96 |
| `[CUDA memset]` | 8.9 | 4,160 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaStreamSynchronize` | 454.8 | 511 |
| `cudaLaunchKernel` | 151.9 | 26,298 |
| `cuLaunchKernel` | 136.9 | 24,768 |
| `cuLaunchKernelEx` | 24.7 | 4,671 |
| `cudaMemsetAsync` | 20.8 | 4,160 |
| `cudaMemcpyAsync` | 5.6 | 387 |

cProfile wall 1114.5 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `Whisper/trt.py:612(forward)` | 1008.0 | 127 |
| `Whisper/trt.py:208(forward)` | 41.0 | 1 |
| `transformers/generation_utils.py:2085(greedy_search)` | 16.0 | 1 |
| `transformers/generation_logits_process.py:732(__call__)` | 12.0 | 127 |
| `/home/klcube/anaconda3/envs/trt86/lib/python3.8/inspect.py:2124(_signature_from_function)` | 3.0 | 381 |
| `{built-in method torch.argmax}` | 3.0 | 127 |
| `{built-in method torch.cat}` | 2.0 | 127 |
| `/home/klcube/anaconda3/envs/trt86/lib/python3.8/inspect.py:2772(__init__)` | 2.0 | 762 |
| `{built-in method torch.rsub}` | 2.0 | 127 |
| `/home/klcube/anaconda3/envs/trt86/lib/python3.8/inspect.py:2218(_signature_from_callable)` | 2.0 | 762/381 |
| `archived_models/NNDF/tensorrt_utils.py:430(__call__)` | 2.0 | 128 |
| `{method 'long' of 'torch._C._TensorBase' objects}` | 2.0 | 127 |

## nndf-port-kv-fp16

[nsys] wall 1144.9 ms · GPU busy 745.3 ms · 유휴 35% · 커널 92,959개 (750/토큰) · 커널 시간 합 751.9 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 315.8 | 42% |
| attention | 225.4 | 30% |
| TRT myelin (fused) | 198.4 | 26% |
| memcpy/memset | 8.3 | 1% |
| decode/sampling | 2.4 | 0% |
| elementwise/copy/etc | 1.6 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `sm80_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize32x32x64_stage6_warpsize2x2x1_tensor16x8x16…` | 242.6 | 23,808 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_relu_stages_64x5_nn_v1` | 52.2 | 3,968 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_stages_64x5_nn_v1` | 10.4 | 124 |
| `__myl_bb0_316_DivCasErfCasAddMulMul_com` | 8.7 | 3,936 |
| `[CUDA memset]` | 7.9 | 3,970 |
| `mha_v2_22` | 6.3 | 125 |
| `mha_v2_24` | 6.3 | 125 |
| `mha_v2_20` | 6.3 | 125 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cuLaunchKernel` | 303.8 | 64,270 |
| `cudaStreamSynchronize` | 196.6 | 250 |
| `cuLaunchKernelEx` | 105.9 | 23,972 |
| `cudaLaunchKernel` | 26.1 | 4,717 |
| `cuStreamWaitEvent` | 18.3 | 20,460 |
| `cudaMemsetAsync` | 18.0 | 3,970 |

cProfile wall 1042.8 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `Whisper/trt_kv.py:316(generate)` | 532.0 | 1 |
| `Whisper/trt_kv.py:281(__call__)` | 474.0 | 125 |
| `{built-in method torch.tensor}` | 16.0 | 1 |
| `{method 'item' of 'torch._C._TensorBase' objects}` | 4.0 | 124 |
| `{built-in method torch.empty}` | 3.0 | 376 |
| `{method 'argmax' of 'torch._C._TensorBase' objects}` | 3.0 | 124 |
| `{method 'to' of 'torch._C._TensorBase' objects}` | 2.0 | 123 |
| `{method 'view' of 'torch._C._TensorBase' objects}` | 1.0 | 123 |
| `{method 'float' of 'torch._C._TensorBase' objects}` | 1.0 | 124 |
| `torch/cuda/__init__.py:704(current_stream)` | 1.0 | 125 |
| `torch/_tensor.py:904(__len__)` | 1.0 | 125 |
| `Whisper/trt_kv.py:278(_address)` | 0.0 | 995 |

## nndf-port-kv-graph-fp16

[nsys] wall 675.1 ms · GPU busy 663.8 ms · 유휴 2% · 커널 79,029개 (637/토큰) · 커널 시간 합 733.0 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 292.0 | 40% |
| attention | 288.0 | 39% |
| TRT myelin (fused) | 141.3 | 19% |
| elementwise/copy/etc | 8.0 | 1% |
| decode/sampling | 2.3 | 0% |
| memcpy/memset | 1.4 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `sm50_xmma_cublas_gemvx_f16f16_f32_f32_tn_n_int32_unit_n_launch_param4x32x32_strided_unit_…` | 161.4 | 20,640 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_tn_n_tilesize32x32x64_stage6_warpsize2x2x1_tensor16x8x16…` | 57.3 | 4,128 |
| `sm80_xmma_gemm_f16f16_f16f16_f16_nn_n_tilesize32x32x64_stage6_warpsize2x2x1_tensor16x8x16…` | 52.2 | 4,128 |
| `__myl_bb0_258_Mov` | 23.8 | 8,256 |
| `__myl_bb0_257_Res` | 13.8 | 4,128 |
| `__myl_bb0_255_Res` | 11.8 | 4,128 |
| `trt_ampere_h16816gemm_64x64_sliced1x2_ldg8_stages_64x5_nn_v1` | 10.5 | 129 |
| `mha_v1_62` | 6.9 | 129 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaEventSynchronize` | 562.3 | 127 |
| `cudaGraphLaunch_v10000` | 70.5 | 129 |
| `cudaStreamSynchronize` | 25.6 | 3 |
| `cudaMemcpyAsync` | 2.0 | 134 |
| `cudaLaunchKernel` | 2.0 | 271 |
| `cuLaunchKernel` | 0.8 | 162 |

cProfile wall 655.0 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `{function Event.synchronize at 0x7fd8fd1c7310}` | 617.0 | 127 |
| `{method 'copy_' of 'torch._C._TensorBase' objects}` | 18.0 | 133 |
| `{function Stream.synchronize at 0x7fd9026f0c10}` | 10.0 | 1 |
| `torch/cuda/graphs.py:81(replay)` | 4.0 | 129 |
| `Whisper/trt_kv.py:550(generate)` | 2.0 | 1 |
| `Whisper/trt_kv.py:281(__call__)` | 1.0 | 1 |
| `torch/cuda/__init__.py:704(current_stream)` | 0.0 | 131 |
| `torch/cuda/_utils.py:7(_get_device_index)` | 0.0 | 133 |
| `{function Event.record at 0x7fd8fd1c70d0}` | 0.0 | 129 |
| `torch/cuda/streams.py:31(__new__)` | 0.0 | 131 |
| `torch/_utils.py:692(_get_device_index)` | 0.0 | 133 |
| `torch/cuda/streams.py:173(record)` | 0.0 | 129 |

## ct2-float16

[nsys] wall 1818.5 ms · GPU busy 618.1 ms · 유휴 66% · 커널 113,869개 (918/토큰) · 커널 시간 합 618.1 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 360.8 | 58% |
| elementwise/copy/etc | 142.0 | 23% |
| softmax | 60.7 | 10% |
| norm | 52.1 | 8% |
| memcpy/memset | 1.5 | 0% |
| decode/sampling | 1.1 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 140.0 | 15,872 |
| `void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_64x64_64x6_tn_align8>(T…` | 88.4 | 7,936 |
| `void at::native::cunn_SoftMaxForward<__half, float, __half, unsigned int, int, at::native…` | 60.7 | 8,032 |
| `void at::native::LayerNormForwardCUDAKernel<__half, unsigned int>(T2, float, const T1 *, …` | 52.1 | 12,189 |
| `void cub::CUB_200700_530_600_610_700_750_800_860_NS::detail::for_each::static_kernel<cub:…` | 39.7 | 15,872 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 36.5 | 3,968 |
| `void cub::CUB_200700_530_600_610_700_750_800_860_NS::detail::for_each::static_kernel<cub:…` | 34.9 | 12,064 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_64x1_tn_align2>(…` | 34.6 | 5,216 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 564.2 | 100,492 |
| `cudaFreeAsync_v11020` | 82.1 | 53,734 |
| `cudaMallocAsync_v11020` | 79.0 | 53,734 |
| `cuLaunchKernel` | 73.6 | 13,377 |
| `cudaMemcpyAsync` | 11.5 | 749 |
| `cuKernelGetFunction` | 7.3 | 13,377 |

cProfile wall 785.7 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `benchmark/ct2/bench.py:51(gen)` | 785.0 | 1 |
| `{built-in method torch._C._cuda_synchronize}` | 1.0 | 1 |
| `{built-in method torch._C._cuda_getDevice}` | 0.0 | 1 |
| `benchmark/common.py:84(_sync)` | 0.0 | 1 |
| `torch/cuda/__init__.py:944(synchronize)` | 0.0 | 1 |
| `torch/cuda/__init__.py:107(_is_compiled)` | 0.0 | 2 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:755(encode)` | 0.0 | 2 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:675(__getitem__)` | 0.0 | 2 |
| `torch/cuda/_utils.py:9(_get_device_index)` | 0.0 | 1 |
| `torch/cuda/__init__.py:116(is_available)` | 0.0 | 2 |
| `{built-in method torch._C._cuda_getDeviceCount}` | 0.0 | 2 |
| `torch/cuda/__init__.py:446(__exit__)` | 0.0 | 1 |

## ct2-int8

[nsys] wall 2367.6 ms · GPU busy 893.9 ms · 유휴 62% · 커널 150,339개 (1212/토큰) · 커널 시간 합 893.9 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 591.5 | 66% |
| elementwise/copy/etc | 187.8 | 21% |
| softmax | 60.4 | 7% |
| norm | 51.9 | 6% |
| memcpy/memset | 1.2 | 0% |
| decode/sampling | 1.1 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void gemmSN_kernel_int32<(int)256, (int)32, (int)4, (int)8, (int)8, (int)1, (bool)1, (int…` | 381.3 | 23,932 |
| `void ctranslate2::ops::quantize_kernel<__half>(const T1 *, unsigned int, float *, signed …` | 92.0 | 24,284 |
| `void ctranslate2::ops::dequantize_gemm_output_kernel<thrust::THRUST_200700_530_600_610_70…` | 65.5 | 20,252 |
| `void at::native::cunn_SoftMaxForward<__half, float, __half, unsigned int, int, at::native…` | 60.4 | 8,032 |
| `void at::native::LayerNormForwardCUDAKernel<__half, unsigned int>(T2, float, const T1 *, …` | 51.9 | 12,189 |
| `void cub::CUB_200700_530_600_610_700_750_800_860_NS::detail::for_each::static_kernel<cub:…` | 39.8 | 15,872 |
| `std::enable_if<!T7, void>::type internal::gemvx::kernel<int, int, __half, __half, __half,…` | 36.5 | 3,968 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_f16_s161616gemm_f16_16x16_64x1_tn_align2>(…` | 34.8 | 5,216 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 754.1 | 144,770 |
| `cudaFreeAsync_v11020` | 170.2 | 126,836 |
| `cudaMallocAsync_v11020` | 168.3 | 126,836 |
| `cudaMemcpyAsync` | 62.8 | 750 |
| `cuLaunchKernel` | 30.1 | 5,569 |
| `cudaStreamSynchronize` | 12.9 | 1 |

cProfile wall 1110.3 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `benchmark/ct2/bench.py:51(gen)` | 1109.0 | 1 |
| `{built-in method torch._C._cuda_synchronize}` | 1.0 | 1 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:675(__getitem__)` | 0.0 | 2 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/os.py:755(encode)` | 0.0 | 2 |
| `torch/cuda/__init__.py:944(synchronize)` | 0.0 | 1 |
| `torch/cuda/__init__.py:116(is_available)` | 0.0 | 2 |
| `torch/cuda/__init__.py:107(_is_compiled)` | 0.0 | 2 |
| `{built-in method torch._C._cuda_getDevice}` | 0.0 | 1 |
| `benchmark/common.py:84(_sync)` | 0.0 | 1 |
| `torch/cuda/_utils.py:9(_get_device_index)` | 0.0 | 1 |
| `/home/klcube/anaconda3/envs/ct2/lib/python3.10/_collections_abc.py:821(get)` | 0.0 | 2 |
| `torch/_utils.py:733(_get_device_attr)` | 0.0 | 1 |

## trtllm-fp16

[torchprof] wall 614.6 ms · GPU busy 470.3 ms · 유휴 23% · 커널 60,130개 (485/토큰) · 커널 시간 합 470.3 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 215.8 | 46% |
| attention | 143.7 | 31% |
| TRT myelin (fused) | 86.0 | 18% |
| decode/sampling | 10.3 | 2% |
| memcpy/memset | 6.4 | 1% |
| softmax | 5.9 | 1% |
| elementwise/copy/etc | 2.3 | 0% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void tensorrt_llm::_v1::kernels::cuda_core_gemm::cudaCoreGemm<__half, __half, 1, 2, 128>(…` | 202.2 | 23,740 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 90.1 | 3,936 |
| `__myl_AddAddCastMeanSubMulMeanAddSqrtDivMulCastMulAdd_0x823596fab576cdfadeae72956e9676f0_…` | 54.3 | 11,685 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 45.3 | 3,936 |
| `__myl_CastCastAddCast_0x8f7a531de317e4c42dc65f73c8aea1d8_com` | 17.9 | 7,872 |
| `__myl_CastCastAddMulMulMulAddMulTanhAddMulMulCast_0x98855d175352d7b1c475cad368ee3918_com` | 9.6 | 3,936 |
| `void tensorrt_llm::_v1::kernels::batchApplyPenalty<__half>(__half const* const*, __half*,…` | 7.7 | 124 |
| `void tensorrt_llm::_v1::kernels::addBiasSoftMax<__half>(__half*, __half**, __half*, float…` | 5.9 | 124 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernelExC` | 445.4 | 91,308 |
| `cuLaunchKernel` | 312.2 | 69,229 |
| `cudaEventSynchronize` | 76.9 | 355 |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | 48.7 | 56,367 |
| `cudaMemcpyAsync` | 40.7 | 7,141 |
| `cudaStreamIsCapturing` | 31.3 | 80,042 |

cProfile wall 542.4 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `tensorrt_llm/runtime/model_runner_cpp.py:928(_initialize_and_fill_output)` | 542.0 | 1 |
| `tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` | 0.0 | 1 |
| `{built-in method torch.tensor}` | 0.0 | 3 |
| `tensorrt_llm/runtime/model_runner_cpp.py:1024(_fill_output)` | 0.0 | 1 |
| `{built-in method torch.floor_divide}` | 0.0 | 1 |
| `benchmark/trtllm/bench.py:52(gen)` | 0.0 | 1 |
| `{method 'disable' of '_lsprof.Profiler' objects}` | 0.0 | 1 |
| `torch/_tensor.py:1161(__iter__)` | 0.0 | 2 |
| `{method 'unbind' of 'torch._C.TensorBase' objects}` | 0.0 | 2 |
| `{built-in method torch._C._cuda_synchronize}` | 0.0 | 2 |
| `torch/utils/_contextlib.py:158(__new__)` | 0.0 | 1 |
| `torch/cuda/__init__.py:1073(synchronize)` | 0.0 | 2 |

## trtllm-int8

[torchprof] wall 642.0 ms · GPU busy 489.0 ms · 유휴 24% · 커널 60,226개 (486/토큰) · 커널 시간 합 489.1 ms

| GPU 시간 분류 | ms | % |
|---|---|---|
| GEMM/GEMV | 234.1 | 48% |
| attention | 142.7 | 29% |
| TRT myelin (fused) | 86.9 | 18% |
| decode/sampling | 10.5 | 2% |
| memcpy/memset | 6.4 | 1% |
| softmax | 5.9 | 1% |
| elementwise/copy/etc | 2.5 | 1% |

| 상위 커널 | ms | 호출 수 |
|---|---|---|
| `void tensorrt_llm::_v1::kernels::weight_only::kernel<tensorrt_llm::_v1::kernels::weight_o…` | 209.7 | 23,616 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 89.2 | 3,936 |
| `__myl_AddAddCastMeanSubMulMeanAddSqrtDivMulCastMulAdd_0x823596fab576cdfadeae72956e9676f0_…` | 54.2 | 11,685 |
| `void tensorrt_llm::_v1::kernels::mmha::masked_multihead_attention_kernel<unsigned short, …` | 45.2 | 3,936 |
| `__myl_CastCastAddCast_0x8f7a531de317e4c42dc65f73c8aea1d8_com` | 18.0 | 7,872 |
| `void tensorrt_llm::_v1::kernels::cuda_core_gemm::cudaCoreGemm<__half, __half, 1, 2, 128>(…` | 10.3 | 124 |
| `__myl_CastCastAddMulMulMulAddMulTanhAddMulMulCast_0x98855d175352d7b1c475cad368ee3918_com` | 9.5 | 3,936 |
| `_ZN7cutlass6KernelINS_4gemm6kernel11GemmFpAIntBINS1_11threadblock15DqMmaMultistageINS1_9G…` | 9.2 | 128 |

| CUDA API (CPU 쪽) | ms | 호출 수 |
|---|---|---|
| `cudaLaunchKernel` | 363.3 | 73,654 |
| `cuLaunchKernel` | 327.3 | 71,042 |
| `cudaLaunchKernelExC` | 120.2 | 23,541 |
| `cudaEventSynchronize` | 72.9 | 363 |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` | 49.8 | 57,705 |
| `cudaMemcpyAsync` | 36.7 | 7,301 |

cProfile wall 561.2 ms (cProfile 오버헤드 포함)

| Python 함수 (tottime 상위) | 자체 ms | 호출 수 |
|---|---|---|
| `tensorrt_llm/runtime/model_runner_cpp.py:928(_initialize_and_fill_output)` | 561.0 | 1 |
| `tensorrt_llm/runtime/model_runner_cpp.py:536(generate)` | 0.0 | 1 |
| `{built-in method torch.tensor}` | 0.0 | 3 |
| `tensorrt_llm/runtime/model_runner_cpp.py:1024(_fill_output)` | 0.0 | 1 |
| `{built-in method torch.floor_divide}` | 0.0 | 1 |
| `benchmark/trtllm/bench.py:52(gen)` | 0.0 | 1 |
| `{method 'disable' of '_lsprof.Profiler' objects}` | 0.0 | 1 |
| `torch/_tensor.py:1161(__iter__)` | 0.0 | 2 |
| `{method 'unbind' of 'torch._C.TensorBase' objects}` | 0.0 | 2 |
| `{built-in method torch._C._cuda_synchronize}` | 0.0 | 2 |
| `torch/cuda/__init__.py:1073(synchronize)` | 0.0 | 2 |
| `torch/utils/_contextlib.py:158(__new__)` | 0.0 | 1 |
