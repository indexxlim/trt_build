"""Parakeet TDT 0.6B v3: fast-gpu-asr (TensorRT 11 + CuPy 디코더). 엔진은 export_fast_gpu_asr.sh로 만든다.

conda env `fast_gpu_asr`:
    CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/parakeet/bench_fast_gpu_asr.py
지연은 bs1 번들, 처리량은 bs64 번들로 잰다 (batch 크기가 export 때 고정이라 번들이 둘이다).
"""

import argparse
import os
import sys

os.environ.setdefault("OMEGACONF_MAX_YAML_EXPANDED_NODES", "1000000")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_asr import measure_latency, measure_throughput, save  # noqa: E402

MODEL = "parakeet-tdt-0.6b-v3"
ENGINES = f"/raid/checkpoint/trt_build/asr_engines/{MODEL}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    from importlib.metadata import version

    from fast_gpu_asr import ASR

    def runner(bs):
        asr = ASR(f"{ENGINES}/fast_gpu_asr-{args.precision}-bs{bs}")
        return lambda audios, lang: asr(audios)[0]

    label = f"fast_gpu_asr {args.precision}"
    latency = measure_latency(MODEL, runner(1), label)
    throughput = measure_throughput(runner(args.batch_size), args.batch_size, label=label)
    save(MODEL, "fast_gpu_asr", args.precision, latency, throughput,
         extra={"env": f"conda fast_gpu_asr (fast-gpu-asr {version('fast-gpu-asr')}, "
                       f"tensorrt {version('tensorrt_cu13')})",
                "decoding": "transducer_greedy_search beam 1"})


if __name__ == "__main__":
    main()
