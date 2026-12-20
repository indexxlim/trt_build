"""Cohere Transcribe 2.0 (2B) / 2.0 Nano: HF transformers 기준 백엔드 (모델 카드 Quick Start 그대로, greedy).

conda env `cohere_asr` (transformers 5.27.1, torch 2.15.0+cu132):
    CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/cohere/bench_hf.py --model cohere-transcribe-2.0 --write-reference
언어는 명시한다 (en / ko). transcript_mode는 기본값 verbatim.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_asr import MODELS, measure_latency, measure_throughput, save  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cohere-transcribe-2.0", choices=[m for m in MODELS if "cohere" in m])
    ap.add_argument("--precision", choices=tuple(DTYPES), default="bf16")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--write-reference", action="store_true")
    args = ap.parse_args()

    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    repo = MODELS[args.model]
    processor = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=DTYPES[args.precision], device_map="cuda").eval()

    def transcribe(audios, lang):
        inputs = processor.apply_transcription_request(audios, language=lang).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs)
        return processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])

    label = f"{args.model} hf {args.precision}"
    latency = measure_latency(args.model, transcribe, label)
    throughput = measure_throughput(transcribe, args.batch_size, label=label)
    save(args.model, "hf_transformers", args.precision, latency, throughput, write_reference=args.write_reference,
         extra={"env": f"conda cohere_asr (transformers {transformers.__version__}, torch {torch.__version__})",
                "decoding": "generate() greedy, transcript_mode=verbatim"})


if __name__ == "__main__":
    main()
