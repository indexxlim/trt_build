"""Parakeet TDT 0.6B v3: NeMo 기준 백엔드 (transcribe() API, TDT greedy_batch 디코딩 = 모델 기본값).

conda env `nemo` (nemo_toolkit 2.6.0, torch 2.9.1):
    CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/parakeet/bench_nemo.py --precision fp32 --write-reference
    CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/parakeet/bench_nemo.py --precision bf16

.nemo 체크포인트는 /raid/checkpoint/trt_build/asr_ckpt/parakeet/ 에 있다 (없으면 HF에서 받는다).
"""

import argparse
import contextlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common_asr import measure_latency, measure_throughput, save  # noqa: E402

MODEL = "parakeet-tdt-0.6b-v3"
NEMO = "/raid/checkpoint/trt_build/asr_ckpt/parakeet/parakeet-tdt-0.6b-v3.nemo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--write-reference", action="store_true")
    args = ap.parse_args()

    import nemo
    import nemo.collections.asr as nemo_asr

    if os.path.exists(NEMO):
        model = nemo_asr.models.ASRModel.restore_from(NEMO, map_location="cuda")
    else:
        model = nemo_asr.models.ASRModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v3", map_location="cuda")
    model.eval()
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if args.precision == "bf16"
           else contextlib.nullcontext())

    def transcribe(audios, lang):
        with torch.inference_mode(), amp:
            hyps = model.transcribe(audios, batch_size=len(audios), verbose=False)
        return [h.text for h in hyps]

    label = f"nemo {args.precision}"
    latency = measure_latency(MODEL, transcribe, label)
    throughput = measure_throughput(transcribe, args.batch_size, label=label)
    save(MODEL, "nemo", args.precision, latency, throughput, write_reference=args.write_reference,
         extra={"env": f"conda nemo (nemo_toolkit {nemo.__version__}, torch {torch.__version__})",
                "decoding": str(model.cfg.decoding.strategy)})


if __name__ == "__main__":
    main()
