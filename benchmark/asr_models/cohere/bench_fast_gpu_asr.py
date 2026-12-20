"""Cohere Transcribe 2.0 / 2.0 Nano: fast-gpu-asr (CohereASR, TensorRT 11 + CUDA graph + decode-attention 플러그인).
엔진은 export_fast_gpu_asr.sh로 만든다. 지연은 bs1 번들, 처리량은 bs64 번들.

conda env `fast_gpu_asr`:
    CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/cohere/bench_fast_gpu_asr.py --model cohere-transcribe-2.0
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_asr import MODELS, measure_latency, measure_throughput, save  # noqa: E402

ENGINES = "/raid/checkpoint/trt_build/asr_engines"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cohere-transcribe-2.0", choices=[m for m in MODELS if "cohere" in m])
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    from importlib.metadata import version

    from fast_gpu_asr import CohereASR

    def runner(bs):
        asr = CohereASR(f"{ENGINES}/{args.model}/fast_gpu_asr-{args.precision}-bs{bs}")
        return lambda audios, lang: asr(audios, language=lang, transcript_mode="verbatim")

    label = f"{args.model} fast_gpu_asr {args.precision}"
    latency = measure_latency(args.model, runner(1), label)
    throughput = measure_throughput(runner(args.batch_size), args.batch_size, label=label)
    save(args.model, "fast_gpu_asr", args.precision, latency, throughput,
         extra={"env": f"conda fast_gpu_asr (fast-gpu-asr {version('fast-gpu-asr')}, "
                       f"tensorrt {version('tensorrt_cu13')})",
                "decoding": "greedy, transcript_mode=verbatim, FP8 없음(A100)"})


if __name__ == "__main__":
    main()
