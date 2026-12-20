# Whisper TensorRT Inference 🎤

This repository demonstrates TensorRT inference with OpenAI's Whisper model for automatic speech recognition (ASR) using [HuggingFace Transformers](https://huggingface.co/transformers/).

## Supported Models

- [Whisper (automatic speech recognition)](https://huggingface.co/openai/whisper-large-v3)
  - openai/whisper-large-v3 (128 mel bins, 32 decoder layers)
  - openai/whisper-large-v3-turbo (128 mel bins, 4 decoder layers)
  - openai/whisper-large-v2: archived results in [README_v2.md](README_v2.md)
- Benchmark only (not converted by this repo): [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and its Nano variant, see [benchmark/asr_models/](benchmark/asr_models/README.md)

## Backend Comparison

Batch 1, greedy, same log-mel input for every backend, measured back to back on one idle A100-SXM4-80GB (GPU 0, 2026-12-18, no other process on the GPU). E2E p50 is encoder plus full decoding. Details and reproduction steps are in [benchmark/README.md](benchmark/README.md).

- EN: librispeech dummy sample, 5.9s audio, 23 tokens
- KO: first 30s of `notebooks/korean_news.mp4`, 124 tokens

### whisper-large-v3

| Group | Backend | Precision | Encoder p50 (ms) | E2E EN p50 (ms) | E2E KO p50 (ms) | vs HF FP16 (EN / KO) | Text == HF |
|---|---|---|---|---|---|---|---|
| baseline | HF transformers `generate` (KV cache) | FP16 | 47.6 | 575.1 | 2643.7 | 1.0x / 1.0x | ✅ |
| legacy | `torch.compile(encoder, backend="torch_tensorrt")` + HF decoder | FP16 | 200.7 | 739.4 | 2849.4 | 0.8x / 0.9x | ✅ |
| legacy | NNDF TensorRT (non-KV, ONNX opset 12) | FP16 | 41.8 | 245.9 | 1100.2 | 2.3x / 2.4x | ❌ EN: one comma missing |
| legacy | Custom TRT v1 following the NNDF flow (KV cache, opset 17, `Whisper/trt_kv.py`) | FP16 | 17.9 | 207.6 | 1050.4 | 2.8x / 2.5x | ✅ |
| legacy | Custom TRT v2 (+ static shapes, on-GPU greedy loop, CUDA graph) | FP16 | 17.7 | 156.6 | 654.6 | 3.7x / 4.0x | ✅ |
| current | CTranslate2 4.8.3 | FP16 | 57.3 | 204.1 | 799.6 | 2.8x / 3.3x | ✅ |
| current | CTranslate2 4.8.3 | INT8 + FP16 | 59.0 | 270.3 | 1109.0 | 2.1x / 2.4x | ✅ |
| current | **TensorRT-LLM 1.2.1** (C++ runtime) | FP16 | - | **124.4** | 572.0 | **4.6x** / 4.6x | ✅ |
| current | **TensorRT-LLM 1.2.1** (C++ runtime) | INT8 weight-only | - | **123.2** | **565.6** | **4.7x / 4.7x** | ✅ |

### whisper-large-v3-turbo

| Group | Backend | Precision | Encoder p50 (ms) | E2E EN p50 (ms) | E2E KO p50 (ms) | vs HF FP16 (EN / KO) | Text == HF |
|---|---|---|---|---|---|---|---|
| baseline | HF transformers `generate` (KV cache) | FP16 | 48.5 | 133.1 | 448.7 | 1.0x / 1.0x | ✅ |
| legacy | `torch.compile(encoder, backend="torch_tensorrt")` + HF decoder | FP16 | 202.1 | 280.3 | 589.0 | 0.5x / 0.8x | ✅ |
| legacy | NNDF TensorRT (non-KV, ONNX opset 12) | FP16 | 41.7 | 84.1 | 248.2 | 1.6x / 1.8x | ✅ |
| legacy | Custom TRT v1 following the NNDF flow (KV cache, opset 17, `Whisper/trt_kv.py`) | FP16 | 17.7 | 44.9 | 173.6 | 3.0x / 2.6x | ✅ |
| legacy | **Custom TRT v2** (+ static shapes, on-GPU greedy loop, CUDA graph) | FP16 | **15.5** | **37.7** | **116.9** | **3.5x / 3.8x** | ✅ |
| current | CTranslate2 4.8.3 | FP16 | 56.0 | 77.7 | 169.4 | 1.7x / 2.6x | ✅ |
| current | CTranslate2 4.8.3 | INT8 + FP16 | 59.2 | 89.8 | 220.1 | 1.5x / 2.0x | ✅ |
| current | TensorRT-LLM 1.2.1 (C++ runtime) | FP16 | - | 38.6 | 132.7 | 3.5x / 3.4x | ✅ |
| current | TensorRT-LLM 1.2.1 (C++ runtime) | INT8 weight-only | - | 41.7 | 135.7 | 3.2x / 3.3x | ✅ |

"Custom TRT v1/v2" follow the NNDF notebook flow (HF → ONNX → TRT engine → greedy) on the same TensorRT 8.6, but the code is new. The original NNDF KV-cache path mixed BART/T5 code and did not run.

Notes:

- v3 and turbo keep their suppress rules in `generation_config.json`, not `config.json`. Every backend applies the same rules (`benchmark/common.py`), and TensorRT-LLM gets them as `bad_words_list`. Without that, TensorRT-LLM puts a stray `"` in front of the v3 EN output.
- NNDF non-KV on v3 EN drops one comma, an FP16 near-tie on that token. Turbo and KO match HF.
- Cause analysis per backend (nsys, torch profiler, cProfile, idle GPU, 2026-12-21). Full evidence is in [benchmark/profiling/README.md](benchmark/profiling/README.md):

| Backend | ΔE2E vs TRT-LLM FP16 (v3 / turbo, KO) | Main cause |
|---|---|---|
| Custom TRT v2 | +83 ms / **−16 ms** | v3: **attention**. Static shapes make self-attention scan all 448 KV slots every step (fixed 20 µs), and the cross-attention `mha_v1` launches only 20 blocks (48 µs) vs TRT-LLM `mmha` at 17 µs. Its FP16 GEMV and zero CPU wait are better than TRT-LLM. Turbo: with 4 layers, TRT-LLM's per-step CPU wait (0.23 ms) and sampling and other small kernels (0.20 ms) outweigh v2's slower attention |
| CTranslate2 FP16 | +228 ms / +37 ms | Unfused elementwise, LayerNorm and softmax kernels (~900/token) plus launch wait, and a 54–62 ms encoder (TRT: 15–18 ms) |
| Custom TRT v1 | +478 ms / +41 ms | Dynamic shapes: 32x32 tensor-core GEMM tiles and long-query `mha_v2` for one query, per-step enqueue and `.item()` sync |
| NNDF non-KV | +528 ms / +116 ms | No KV cache, so the decoder recomputes everything every step |
| HF transformers | +2072 ms / +316 ms | Python op dispatch: the GPU waits on the CPU ~70% of the time |
| `torch_tensorrt` encoder | +2277 ms / +456 ms | HF decoder wait plus an FP32 encoder (`aten.mm/bmm` unsupported), 198–225 ms |

### Throughput (batch 64)

Same 512 LibriSpeech test-clean utterances (1.14 h, mean 8 s) for every model, batch 64, idle A100. RTFx = audio duration / processing time, including feature extraction.

| Model | HF transformers | CTranslate2 FP16 | TensorRT-LLM FP16 (batch 64 engine) |
|---|---:|---:|---:|
| whisper-large-v3 | 156.5 | 91.5 | **199.0** |
| whisper-large-v3-turbo | **299.2** | 117.8 | 281.7 |

Whisper pads every clip to 30 s, and turbo keeps the full 32-layer encoder, so batched throughput is bound by the encoder and the backend matters much less than at batch 1.

### Other ASR models: Parakeet TDT and Cohere Transcribe

Same EN/KO audio and the same throughput set as above. Parakeet TDT v3 does not support Korean. "Same" means identical text to the reference backend (Parakeet: NeMo FP32, Cohere: HF transformers). Code and setup: [benchmark/asr_models/](benchmark/asr_models/README.md).

| Model | Backend | Precision | E2E EN p50 (ms) | E2E KO p50 (ms) | RTFx (batch 64) | Text |
|---|---|---|---:|---:|---:|---|
| parakeet-tdt-0.6b-v3 | NeMo 2.6.0 | FP32 | 52.2 | - | 315.7 | reference |
| parakeet-tdt-0.6b-v3 | NeMo 2.6.0 | BF16 | 70.1 | - | 969.3 | same |
| parakeet-tdt-0.6b-v3 | HF transformers 5.27.1 | BF16 | 102.8 | - | 360.4 | same |
| parakeet-tdt-0.6b-v3 | **fast-gpu-asr 0.3.0** | BF16 | **9.5** | - | **1,958.1** | same |
| cohere-transcribe-2.0 | HF transformers 5.27.1 | BF16 | 368.9 | 1,970.2 | 178.5 | reference |
| cohere-transcribe-2.0 | **fast-gpu-asr 0.3.0** | BF16 | **34.4** | **174.2** | **781.7** | same |
| cohere-transcribe-2.0-nano | HF transformers 5.27.1 | BF16 | 237.9 | 1,489.5 | 292.7 | reference |
| cohere-transcribe-2.0-nano | **fast-gpu-asr 0.3.0** | BF16 | **17.0** | **89.2** | **2,085.2** | 1 KO word differs (CER 0.006) |

fast-gpu-asr runs on TensorRT 11 with CUDA graphs and custom decode kernels. On A100 there is no FP8, so Cohere runs in BF16. vLLM was not tested because Cohere Transcribe 2.0 is only supported through a dedicated Docker image.

### Top-5: accuracy and speed

Accuracy is cited, not measured. English: average WER over 9 sets on the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) v1.19.1 (15 Dec 2026). Korean: FLEURS CER from the [Cohere Transcribe 2.0 model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Cohere's own runs). Speed is our A100 measurement with each model's fastest backend. Sources: [benchmark/asr_models/published_accuracy.json](benchmark/asr_models/published_accuracy.json).

Ranking: grouped by English WER (< 6%, 6–8%, ≥ 8%), then by throughput within a group.

| Rank | Model | EN WER % | KO CER % | E2E EN p50 (ms) | E2E KO p50 (ms) | RTFx (batch 64) | Fastest backend |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | cohere-transcribe-2.0-nano | 5.77 | 2.67 | 17.0 | 89.2 | 2,085.2 | fast-gpu-asr BF16 |
| 2 | cohere-transcribe-2.0 | **4.97** | **2.28** | 34.4 | 174.2 | 781.7 | fast-gpu-asr BF16 |
| 3 | parakeet-tdt-0.6b-v3 | 7.04 | n/a (no Korean) | **9.5** | - | 1,958.1 | fast-gpu-asr BF16 |
| 4 | whisper-large-v3-turbo | 8.75 | not reported | 37.7 | 116.9 | 299.2 | latency: custom TRT v2 / throughput: HF |
| 5 | whisper-large-v3 | 8.24 | 2.69 | 123.2 | 565.6 | 199.0 | TensorRT-LLM (INT8 latency, FP16 throughput) |

## Setup

Follow the setup steps in the TensorRT OSS repository. It is recommended to experiment inside Docker container.
For a smoother setup experience, it is recommended to use [Poetry](https://python-poetry.org/) to install requirements:

```bash
poetry install # one-time setup
poetry add <path_to_trt_wheel> # see top level repo README.md on how to get TensorRT wheels.
poetry run python run.py <args> # execute program
```

However requirements.txt are also provided:

```bash
pip3 install -r requirements.txt # install requirements
python run.py <args> # execute program
```

Tested with Python 3.8 (conda env `trt`) and NVIDIA driver 580, no Docker needed. The pinned versions matter: `Whisper/*.py` uses old `transformers.generation_utils` APIs and TensorRT 8.6 `PreviewFeature`s.

**Please note that due to end-of-life, Python <= 3.6 is no longer supported.**

## File Structure

```bash
.
├── Whisper              # Whisper directory
│   ├── WhisperModelConfig.py # Model configuration and variant-specific parameters
│   ├── checkpoint.toml       # Example inputs and baseline outputs
│   ├── export.py            # Model conversions between Torch, TRT, ONNX
│   ├── frameworks.py        # PyTorch inference script
│   ├── onnxrt.py           # OnnxRT inference script
│   ├── trt.py              # TensorRT inference script (NNDF, non-KV)
│   ├── trt_kv.py           # Custom TensorRT KV-cache path: v1 (dynamic) and v2 (static shapes + CUDA graph)
│   └── measurements.py     # Performance measurement script
├── notebooks           # Jupyter notebooks for Whisper
│   ├── whisper.ipynb  # Original demo notebook
│   ├── whisper2.ipynb # Fixed notebook: opset 17 + KV-cache TensorRT
│   └── korean_news.mp4 # Sample audio/video file
├── benchmark           # Backend comparison: HF, Torch-TensorRT, NNDF TRT, custom TRT v1/v2, CTranslate2, TensorRT-LLM
│   ├── nndf_legacy/ ct2/ trtllm/   # one folder per backend (each with requirements.txt and README)
│   ├── asr_models/     # Parakeet TDT / Cohere Transcribe (NeMo, HF, fast-gpu-asr) + Whisper throughput + Top-5
│   ├── fast_gpu_asr/   # Whisper port onto fast-gpu-asr's decoder (record only, not in the tables)
│   ├── results/        # <variant or model>/*.json, RESULTS.md, ASR_MODELS.md
│   ├── profiling/      # nsys / torch profiler / cProfile per backend, per variant (large-v3/, large-v3-turbo/, large-v2/)
│   └── experiments/    # standalone experiments behind the numbers in the docs
├── archived_models     # Other models (BART, GPT2, T5, NNDF)
└── run.py             # main entry script
```

## How to run Whisper inference

`run.py` is the main entry point for Whisper demos. `compare` and `run` are two most common actions.

### Compare Performance

The `compare` action compares PyTorch framework and TensorRT inference:

```bash
python3 run.py compare Whisper --variant openai/whisper-large-v2 --working-dir temp
```

### Run Specific Framework

The `run` action executes a specific inference framework:

```bash
# PyTorch inference
python3 run.py run Whisper frameworks --variant openai/whisper-large-v2 --working-dir temp

# TensorRT inference
python3 run.py run Whisper trt --variant openai/whisper-large-v2 --working-dir temp
```

## How to run with different precisions

TensorRT by default uses TF32 precision. To experiment with FP16 precision:

```bash
python3 run.py run Whisper trt --variant openai/whisper-large-v2 --working-dir temp --fp16
```

## Audio Input

Whisper processes audio files. Supported formats include:
- WAV, MP3, FLAC, M4A, and other common audio formats
- Video files (audio will be extracted)

Place your audio/video files in the working directory or specify the path in the checkpoint.toml configuration.

## Performance Measurement

Use timing parameters to control measurement:

```bash
python3 run.py run Whisper trt --variant openai/whisper-large-v2 --working-dir temp --iterations 10 --warmup 3 --percentile 50
```

Parameters:
- `--iterations <int>`: Number of iterations to measure (default 10)
- `--warmup <int>`: Number of warmup iterations (default 3)
- `--percentile <int>`: Percentile for measurement (default 50, i.e. median)

## Jupyter Notebook Demo

For interactive exploration, use the provided Jupyter notebook:

```bash
jupyter notebook notebooks/whisper.ipynb
```

The notebook includes:
- Audio preprocessing examples
- Model inference comparisons
- Performance analysis
- Visualization of results

## Testing

Run tests using pytest:

```bash
pytest tests/
```

## Troubleshooting

### CUDA/cuBLAS Errors

If you encounter CUDA errors, check your LD_LIBRARY_PATH for conflicting CUDA versions:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Audio Loading Issues

Ensure ffmpeg is installed for audio processing:

```bash
# Ubuntu/Debian
sudo apt update && sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

## License

See LICENSE.txt for details.

## Archived Models

Other TensorRT inference examples (BART, GPT2, T5, NNDF) have been moved to `archived_models/` directory.

## Conclusion

**Whisper large-v3: TensorRT-LLM 1.2.1 is fastest, about 4.6–4.7x faster than HF transformers with identical text.** FP16 and INT8 weight-only are within 1%. Its decoding attention kernel (`masked_multihead_attention`, which reads only the real KV length) and M=1 GEMV win. Custom TRT v2 on plain TensorRT 8.6 is next (4.0x on KO). Its attention is about 2x slower.

**Whisper large-v3-turbo: Custom TRT v2 is fastest (KO 117 ms, 3.8x), ahead of TensorRT-LLM FP16 (133 ms).** With only 4 decoder layers, one token costs only ~0.7 ms of GPU time. TensorRT-LLM's fixed per-step costs then dominate: 0.23 ms of CPU wait and 0.20 ms of sampling and other small kernels per token. v2 runs its greedy loop on the GPU inside a CUDA graph, so it pays neither. On GPU kernels alone TensorRT-LLM is still faster, and both encoders take 15–16 ms.

| Rank | large-v3 backend | E2E KO 30s | vs HF | large-v3-turbo backend | E2E KO 30s | vs HF |
|---|---|---|---|---|---|---|
| 1 | **TensorRT-LLM INT8 weight-only** | **566 ms** | **4.7x** | **Custom TRT v2** | **117 ms** | **3.8x** |
| 2 | TensorRT-LLM FP16 | 572 ms | 4.6x | TensorRT-LLM FP16 | 133 ms | 3.4x |
| 3 | Custom TRT v2 | 655 ms | 4.0x | TensorRT-LLM INT8 weight-only | 136 ms | 3.3x |
| 4 | CTranslate2 FP16 | 800 ms | 3.3x | CTranslate2 FP16 | 169 ms | 2.6x |
| 5 | Custom TRT v1 | 1050 ms | 2.5x | Custom TRT v1 | 174 ms | 2.6x |
| 6 | NNDF TensorRT (non-KV) | 1100 ms | 2.4x | CTranslate2 INT8 | 220 ms | 2.0x |
| 7 | CTranslate2 INT8 | 1109 ms | 2.4x | NNDF TensorRT (non-KV) | 248 ms | 1.8x |
| - | HF transformers FP16 (baseline) | 2644 ms | 1.0x | HF transformers FP16 (baseline) | 449 ms | 1.0x |
| - | Torch-TensorRT 1.4.0 `torch.compile` | 2849 ms | 0.9x | Torch-TensorRT 1.4.0 `torch.compile` | 589 ms | 0.8x |

**Across models:** if Whisper is not required, Parakeet TDT v3 (English and European languages) and Cohere Transcribe 2.0 (14 languages including Korean) on fast-gpu-asr are both more accurate on the published English benchmarks and much faster. They have 3–13x lower batch-1 latency than the best Whisper large-v3 backend, and 4–10x higher batched throughput.

**What did not help:**

- INT8 at batch 1 brought little: CTranslate2 INT8 was slower than FP16, and TensorRT-LLM weight-only INT8 was within 1% of FP16 on large-v3 and 2–8% slower on turbo.
- Torch-TensorRT 1.4.0 `torch.compile` was slower than eager. `aten.mm/bmm` are unsupported, and the decoder recompiles every step.
- Porting Whisper onto fast-gpu-asr's decoder (`benchmark/fast_gpu_asr/`) worked but was slower than TensorRT-LLM, so it is not in the tables.

Details: [benchmark/README.md](benchmark/README.md) · experiment log: [benchmark/EXPERIMENTS.md](benchmark/EXPERIMENTS.md) · large-v2 results and profiling-based cause analysis: [README_v2.md](README_v2.md)
