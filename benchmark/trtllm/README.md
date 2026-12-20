# trtllm — TensorRT-LLM 1.2.1

conda env `trtllm` (python 3.12, tensorrt_llm 1.2.1, TensorRT 10.14, torch 2.9.1+cu130)

```bash
conda create -n trtllm -c conda-forge python=3.12 openmpi mpi4py && conda activate trtllm
pip install -r benchmark/trtllm/requirements.txt
# 아래 activate 스크립트를 만든 뒤 env를 다시 activate 한다

# assets: OpenAI 원본 체크포인트와 tokenizer (mel_filters.npz에 mel_80, mel_128이 모두 들어 있다)
# .pt는 /raid/checkpoint/trt_build/trtllm_assets/에 받고 assets/에 심볼릭 링크로 둔다 (URL 경로의 해시 = sha256)
cd benchmark/trtllm/assets
curl -O https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/multilingual.tiktoken
curl -O https://raw.githubusercontent.com/openai/whisper/main/whisper/assets/mel_filters.npz
curl -o large-v3.pt https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt
curl -o large-v3-turbo.pt https://openaipublic.azureedge.net/main/whisper/models/aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a/large-v3-turbo.pt
# (이전 기록) large-v2: .../81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/large-v2.pt
cd -

# models/ 는 /raid/checkpoint/trt_build/trtllm_models 로 가는 심볼릭 링크
for v in large-v3 large-v3-turbo; do
  WHISPER_VARIANT=$v bash benchmark/trtllm/build.sh                   # FP16 -> models/engine_<v>_fp16
  WHISPER_VARIANT=$v WEIGHT_ONLY=int8 bash benchmark/trtllm/build.sh  # INT8 weight-only -> models/engine_<v>_int8
done
CUDA_VISIBLE_DEVICES=0 WHISPER_VARIANT=large-v3 python benchmark/trtllm/bench.py --engine fp16
```

- `upstream/`은 NVIDIA/TensorRT-LLM `v1.2.1`의 `examples/models/core/whisper` 원본이다. `convert_checkpoint.py`를 그대로 쓴다.
- 빌드 설정은 batch 1, beam 1, 디코더 `max_seq_len 448`이다. 예제 기본값 114로는 한국어 30초(124토큰)를 처리할 수 없다.
- `convert_checkpoint.py`는 `--model_name large-v3`, `large-v3-turbo`를 원래 지원한다. 128-mel과 turbo의 4층 디코더는 체크포인트의 dims에서 읽는다.
- 실행은 예제와 같이 C++ runtime(`ModelRunnerCpp`)을 쓴다. 인코더와 디코더를 한 번에 실행하므로 인코더 시간을 따로 잴 수 없다.
- 예제는 plain greedy인데, `generation_config.json`의 `suppress_tokens`(88개)를 `bad_words_list`로 넣어 HF와 같은 조건으로 맞췄다. large-v3 EN은 suppress 없이 돌리면 맨 앞에 `"`(토큰 1)를 내서 HF와 달라진다(`--no-suppress`, `experiments/out/tensorrt_llm_large-v3-fp16-nosuppress.json`). 시간 차이는 측정 오차 수준이었다(EN 118.3 vs 120.9ms).
- `begin_suppress_tokens`(첫 토큰에서 공백, EOT 금지)는 TensorRT-LLM에 해당 기능이 없어 적용하지 않았다. 이번 샘플에서는 영향이 없었다.
- GPU를 다른 작업과 같이 쓰므로 `kv_cache_free_gpu_memory_fraction`은 예제의 0.9 대신 0.2로 두었다.

## 환경 주의사항

- TensorRT-LLM 1.2.1 wheel은 CUDA 13 빌드다. PyPI 기본 `torch==2.9.1`은 cu128이라 `libcublasLt.so.13` ImportError가 난다. 그래서 `torch==2.9.1+cu130`을 쓴다(requirements.txt 참고).
- CUDA 13 런타임 lib(`site-packages/nvidia/cu13/lib`)이 검색 경로에 없으면 `libnvrtc.so.13` ImportError가 난다. 그래서 `$CONDA_PREFIX/etc/conda/activate.d/cu13_libs.sh`를 만든다.

  ```bash
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONNOUSERSITE=1
  ```

- pyarrow 18 이상은 numpy 2를 요구하는데 tensorrt_llm은 numpy 1.26을 쓴다. 그래서 `pyarrow<18`로 고정한다.
