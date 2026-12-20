"""E14. fast-gpu-asr 런타임으로 돌린 Whisper의 시간 분해 (conda env `fast_gpu_asr`, 엔진 필요).

1) CUDA event로 인코더, cross-K/V, decoder step 엔진 1회, 8 step CUDA graph replay(step당)를 잰다(프로파일러 없음).
2) TensorRT IProfiler로 decoder step의 layer별 시간을 묶어 본다. 레이어마다 동기화하므로 합계가 실제보다 크다.
   비율만 본다.

    CUDA_VISIBLE_DEVICES=0 python benchmark/experiments/fast_gpu_asr_step_time.py
"""
import collections
import json
import os
import re
import sys

import _paths

sys.path.append(os.path.join(_paths.BENCH_DIR, "fast_gpu_asr"))

import cupy as cp  # noqa: E402
import tensorrt as trt  # noqa: E402

import bench as B  # noqa: E402  benchmark/fast_gpu_asr/bench.py
from common import load_inputs  # noqa: E402


def make_decoder(dev, st, use_graphs):
    with open(B.MODEL_DIR / "config.json") as f:
        c = json.load(f)
    cap = c["cache_capacity"]
    return B.AEDGreedyDecoder(B.MODEL_DIR / "cross_kv.engine", {cap: B.MODEL_DIR / f"decoder_{cap}.engine"},
                              c["n_layers"], c["n_heads"], c["n_heads"], c["head_dim"], c["max_positions"],
                              c["eos_id"], dev, st, use_graphs=use_graphs)


class LayerTimes(trt.IProfiler):
    def __init__(self):
        super().__init__()
        self.t = collections.Counter()

    def report_layer_time(self, name, ms):
        self.t[name] += ms


def main():
    dev = cp.cuda.Device(0)
    with dev:
        B.load_tensorrt_plugins()
        st = cp.cuda.Stream(null=False, non_blocking=True)
        enc = B.EncoderRunner(B.MODEL_DIR / "encoder.engine", st)
        dec = make_decoder(dev, st, True)
        lengths = cp.full((1,), 1500, cp.int32)
    x = load_inputs()["ko"]

    def ev(fn, n):
        a, b = cp.cuda.Event(), cp.cuda.Event()
        with dev, st:
            fn()
            a.record(st)
            for _ in range(n):
                fn()
            b.record(st)
            b.synchronize()
        return cp.cuda.get_elapsed_time(a, b) / n

    with dev, st:
        ids = dec.decode_batches(iter([(enc(x["features"]), lengths)]), x["prompt"])[0]
        eo = enc(x["features"])
    lines = [f"KO {len(ids) + 1}토큰(EOT 포함), 프롬프트 4토큰도 1 step씩",
             f"encoder           {ev(lambda: enc(x['features']), 20):7.3f} ms",
             f"cross-K/V         {ev(lambda: dec._stage(eo), 20):7.3f} ms",
             f"decoder step 1회  {ev(lambda: dec.decoder.execute_async_v3(st.ptr), 100):7.3f} ms (마지막 위치, TRT만)",
             f"graph replay/8    {ev(lambda: dec.graphs[4].launch(st), 20) / 8:7.3f} ms/step (step + argmax 커널)"]

    # layer별 (IProfiler는 CUDA graph와 같이 못 쓰므로 graph 없는 decoder로)
    with dev:
        dec2 = make_decoder(dev, st, False)
    with dev, st:
        dec2.decode_batches(iter([(enc(x["features"]), lengths)]), x["prompt"])
    prof = LayerTimes()
    dec2.decoder.profiler = prof
    n = 20
    with dev, st:
        for _ in range(n):
            dec2.decoder.execute_async_v3(st.ptr)
        st.synchronize()
    groups = collections.Counter()
    for name, ms in prof.t.items():
        if name.startswith("node__symbolic_multi_out"):
            key = "self-attention (decode_self_attention 플러그인)"
        elif name.startswith("node__symbolic"):
            key = "cross-attention (decode_attention 플러그인)"
        elif "MatMul" in name or "linear" in name or "Fc" in name:
            key = "행렬곱 (myelin MatMul/Fc/linear)"
        elif "Mean" in name:
            key = "LayerNorm (FP32) + residual"
        else:
            key = "기타: " + re.sub(r"\d+", "#", name)[:50]
        groups[key] += ms / n
    total = sum(groups.values())
    lines.append(f"\nIProfiler decoder step 합계 {total:.2f} ms (레이어별 동기화 포함, 비율만 의미)")
    lines += [f"  {v:6.3f} ms  {v / total:5.1%}  {k}" for k, v in groups.most_common()]
    print("\n".join(lines))
    with open(os.path.join(_paths.OUT_DIR, f"fast_gpu_asr_step_time_{B.TAG}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
