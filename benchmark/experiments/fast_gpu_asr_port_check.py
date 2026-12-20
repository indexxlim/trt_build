"""E14. fast-gpu-asr용 Whisper export가 수식상 맞는지 확인 (conda env `fast_gpu_asr`, 엔진 필요).

fast_gpu_asr/export.py의 모듈(head_dim 0-padding, q sqrt(2) 보정, 플러그인 eager 대체 경로)을 CPU FP32로
greedy decoding 해서 HF FP32 정답(data/reference.json)과 텍스트를 비교한다. 이어서 인코더만 TRT FP16 엔진으로
바꿔 같은 비교를 하고, 매 step 1·2위 logit 차이(margin)의 최솟값과 그 위치를 출력한다.
FP16 디코더 엔진이 HF와 갈린 토큰이 수치상 거의 동점인지 확인하려는 것이다.

    CUDA_VISIBLE_DEVICES=0 python benchmark/experiments/fast_gpu_asr_port_check.py   # CPU에서 수 분
"""
import os
import sys

import _paths

sys.path.append(os.path.join(_paths.BENCH_DIR, "fast_gpu_asr"))

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import bench as B  # noqa: E402  benchmark/fast_gpu_asr/bench.py
import export as E  # noqa: E402  benchmark/fast_gpu_asr/export.py
from common import load_inputs, load_reference  # noqa: E402


def greedy(cfg, ckv, step, eo, prompt):
    cross = ckv(eo)
    cache = tuple(torch.zeros(1, cfg["decoder_attention_heads"], E.MAX_POSITIONS, E.PLUGIN_HEAD_DIM)
                  for _ in range(2 * cfg["decoder_layers"]))
    out, margins, cur = [], [], prompt[0]
    for pos in range(E.MAX_POSITIONS - 1):
        logits, *cache = step(torch.tensor([[cur]], dtype=torch.int32), torch.tensor([pos]),
                              torch.tensor([E.N_FRAMES], dtype=torch.int32), tuple(cache), cross)
        if pos + 1 < len(prompt):
            cur = prompt[pos + 1]
            continue
        top = torch.topk(logits[0].float(), 2)
        cur = int(top.indices[0])
        if cur == cfg["eos_token_id"]:
            break
        margins.append(float(top.values[0] - top.values[1]))
        out.append(cur)
    return out, margins


def main():
    torch.set_num_threads(32)
    sd, cfg, _ = E.load_hf()
    enc, ckv, step = E.WhisperEncoder(sd, cfg).eval(), E.CrossKeyValues(sd, cfg).eval(), E.DecoderStep(sd, cfg).eval()
    del sd
    dev = cp.cuda.Device(0)
    with dev:
        B.load_tensorrt_plugins()
        st = cp.cuda.Stream(null=False, non_blocking=True)
        trt_enc = B.EncoderRunner(B.MODEL_DIR / "encoder.engine", st)
    tok = B.Tokenizer.from_file(str(B.MODEL_DIR / "tokenizer.json"))
    ref = load_reference()
    lines = []
    with torch.inference_mode():
        for s, x in load_inputs().items():
            eo32 = enc(torch.from_numpy(x["features"]))
            with dev, st:
                eo16 = torch.from_numpy(cp.asnumpy(trt_enc(x["features"])).astype(np.float32))
            d = (eo16 - eo32).abs()
            lines.append(f"{s}: 인코더 TRT FP16 vs eager FP32 |diff| mean {float(d.mean()):.4f}, max {float(d.max()):.2f}"
                         f" (|출력| mean {float(eo32.abs().mean()):.3f})")
            for tag, eo in (("eager FP32 인코더+디코더", eo32), ("TRT FP16 인코더 + eager FP32 디코더", eo16)):
                ids, m = greedy(cfg, ckv, step, eo, x["prompt"])
                i = int(np.argmin(m))
                lines.append(f"{s}: {tag}: 텍스트 == HF {tok.decode(ids, skip_special_tokens=True) == ref[s]['text']}, "
                             f"{len(ids)}토큰, 최소 margin {m[i]:.3f} (step {i}, 앞 토큰 "
                             f"{tok.decode(ids[max(0, i - 2):i])!r})")
            print("\n".join(lines[-3:]), flush=True)
    with open(os.path.join(_paths.OUT_DIR, f"fast_gpu_asr_port_check_{B.TAG}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
