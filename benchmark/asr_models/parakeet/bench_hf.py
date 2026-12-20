"""Parakeet TDT 0.6B v3: HF transformers (ParakeetForTDT, generate() greedy).

conda env `cohere_asr` (transformers 5.27.1, torch 2.15.0+cu132):
    CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/parakeet/bench_hf.py --precision bf16
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_asr import MODELS, SR, measure_latency, measure_throughput, save  # noqa: E402

MODEL = "parakeet-tdt-0.6b-v3"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=tuple(DTYPES), default="bf16")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    import transformers
    from transformers import AutoModelForTDT, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODELS[MODEL])
    model = AutoModelForTDT.from_pretrained(MODELS[MODEL], dtype=DTYPES[args.precision], device_map="cuda").eval()

    def transcribe(audios, lang):
        inputs = processor(audios, sampling_rate=SR).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, return_dict_in_generate=True)
        return [t.strip() for t in processor.decode(out.sequences, skip_special_tokens=True)]

    label = f"hf {args.precision}"
    latency = measure_latency(MODEL, transcribe, label)
    throughput = measure_throughput(transcribe, args.batch_size, label=label)
    save(MODEL, "hf_transformers", args.precision, latency, throughput,
         extra={"env": f"conda cohere_asr (transformers {transformers.__version__}, torch {torch.__version__})",
                "decoding": "generate() greedy"})


if __name__ == "__main__":
    main()
