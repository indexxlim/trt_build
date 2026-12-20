whisper-large-v3-turbo

| 구분 | 백엔드 | 정밀도 | 인코더 p50 (ms) | E2E EN p50 (ms) | E2E KO p50 (ms) | HF FP16 대비 (EN / KO) | 텍스트 == HF | 측정 시각 |
|---|---|---|---|---|---|---|---|---|
| 기준선 | HF transformers generate (cache) | fp16 | 48.5 | 133.1 | 448.7 | 1.0x / 1.0x | ✅ | 12-18T04:16 |
| 레거시 | torch.compile(encoder, backend="torch_tensorrt") + HF decoder | fp16 | 202.1 | 280.3 | 589.0 | 0.5x / 0.8x | ✅ | 12-18T04:22 |
| 레거시 | NNDF TensorRT (non-KV, opset 12) | fp16 | 41.7 | 84.1 | 248.2 | 1.6x / 1.8x | ✅ | 12-18T04:22 |
| 레거시 | NNDF 흐름 자체 구현 TensorRT v1 (KV cache, opset 17) | fp16 | 17.7 | 44.9 | 173.6 | 3.0x / 2.6x | ✅ | 12-18T04:22 |
| 레거시 | NNDF 흐름 자체 구현 TensorRT v2 (+정적 shape, GPU 루프, CUDA graph) | fp16 | 15.5 | 37.7 | 116.9 | 3.5x / 3.8x | ✅ | 12-18T04:23 |
| 현행 | CTranslate2 | float16 | 56.0 | 77.7 | 169.4 | 1.7x / 2.6x | ✅ | 12-18T04:23 |
| 현행 | CTranslate2 | int8_float16 | 59.2 | 89.8 | 220.1 | 1.5x / 2.0x | ✅ | 12-18T04:23 |
| 현행 | TensorRT-LLM (C++ runtime) | fp16 | - | 38.6 | 132.7 | 3.5x / 3.4x | ✅ | 12-18T04:23 |
| 현행 | TensorRT-LLM (C++ runtime) | int8 | - | 41.7 | 135.7 | 3.2x / 3.3x | ✅ | 12-18T04:24 |

GPU (측정 시점 nvidia-smi):
  NVIDIA A100-SXM4-80GB, 1501 MiB, 81920 MiB, 96 %
  NVIDIA A100-SXM4-80GB, 17621 MiB, 81920 MiB, 86 %
  NVIDIA A100-SXM4-80GB, 18205 MiB, 81920 MiB, 0 %
  NVIDIA A100-SXM4-80GB, 18207 MiB, 81920 MiB, 79 %
  NVIDIA A100-SXM4-80GB, 2557 MiB, 81920 MiB, 93 %
  NVIDIA A100-SXM4-80GB, 569 MiB, 81920 MiB, 23 %
  NVIDIA A100-SXM4-80GB, 617 MiB, 81920 MiB, 11 %
  NVIDIA A100-SXM4-80GB, 643 MiB, 81920 MiB, 22 %
  NVIDIA A100-SXM4-80GB, 7015 MiB, 81920 MiB, 0 %
