whisper-large-v3

| 구분 | 백엔드 | 정밀도 | 인코더 p50 (ms) | E2E EN p50 (ms) | E2E KO p50 (ms) | HF FP16 대비 (EN / KO) | 텍스트 == HF | 측정 시각 |
|---|---|---|---|---|---|---|---|---|
| 기준선 | HF transformers generate (cache) | fp16 | 47.6 | 575.1 | 2643.7 | 1.0x / 1.0x | ✅ | 12-18T04:05 |
| 레거시 | torch.compile(encoder, backend="torch_tensorrt") + HF decoder | fp16 | 200.7 | 739.4 | 2849.4 | 0.8x / 0.9x | ✅ | 12-18T04:12 |
| 레거시 | NNDF TensorRT (non-KV, opset 12) | fp16 | 41.8 | 245.9 | 1100.2 | 2.3x / 2.4x | ❌ CER 0.014 | 12-18T04:12 |
| 레거시 | NNDF 흐름 자체 구현 TensorRT v1 (KV cache, opset 17) | fp16 | 17.9 | 207.6 | 1050.4 | 2.8x / 2.5x | ✅ | 12-18T04:13 |
| 레거시 | NNDF 흐름 자체 구현 TensorRT v2 (+정적 shape, GPU 루프, CUDA graph) | fp16 | 17.7 | 156.6 | 654.6 | 3.7x / 4.0x | ✅ | 12-18T04:13 |
| 현행 | CTranslate2 | float16 | 57.3 | 204.1 | 799.6 | 2.8x / 3.3x | ✅ | 12-18T04:14 |
| 현행 | CTranslate2 | int8_float16 | 59.0 | 270.3 | 1109.0 | 2.1x / 2.4x | ✅ | 12-18T04:14 |
| 현행 | TensorRT-LLM (C++ runtime) | fp16 | - | 124.4 | 572.0 | 4.6x / 4.6x | ✅ | 12-18T04:15 |
| 현행 | TensorRT-LLM (C++ runtime) | int8 | - | 123.2 | 565.6 | 4.7x / 4.7x | ✅ | 12-18T04:15 |

GPU (측정 시점 nvidia-smi):
  NVIDIA A100-SXM4-80GB, 1335 MiB, 81920 MiB, 22 %
  NVIDIA A100-SXM4-80GB, 18189 MiB, 81920 MiB, 95 %
  NVIDIA A100-SXM4-80GB, 19461 MiB, 81920 MiB, 89 %
  NVIDIA A100-SXM4-80GB, 19731 MiB, 81920 MiB, 0 %
  NVIDIA A100-SXM4-80GB, 2365 MiB, 81920 MiB, 98 %
  NVIDIA A100-SXM4-80GB, 4221 MiB, 81920 MiB, 98 %
  NVIDIA A100-SXM4-80GB, 617 MiB, 81920 MiB, 21 %
  NVIDIA A100-SXM4-80GB, 811 MiB, 81920 MiB, 23 %
  NVIDIA A100-SXM4-80GB, 9579 MiB, 81920 MiB, 0 %
