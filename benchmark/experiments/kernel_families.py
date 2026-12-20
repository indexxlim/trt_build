"""E18. TensorRT-LLM vs 자체 구현 v1/v2 디코더 커널을 종류별로 묶어 토큰당 시간으로 비교 (large-v3, large-v3-turbo).

profiling/<variant>/<tag>/ 의 trace CSV(run_profile.sh 결과)에서 E2E 구간 안, 디코더 경계 이후 커널만 센다.
값은 프로파일러 아래 커널 시간 합이다. v2는 CUDA graph 노드 기록 때문에 실제보다 크다
(실제 step 시간은 v2_step_time.py: large-v3 5.00ms, turbo 0.91ms).

    python benchmark/experiments/kernel_families.py      # -> out/kernel_families_v3.txt
"""
import collections
import csv
import json
import os
import re
import statistics as st

import _paths

PROF = os.path.join(_paths.BENCH_DIR, "profiling")
MARK = {"trtllm-fp16": r"paged_kv|cudaCoreGemm", "trtllm-int8": r"paged_kv",
        "nndf-port-kv-graph-fp16": r"gemvx", "nndf-port-kv-fp16": r"tilesize32x32"}
FAMILIES = [
    (r"^mha_v1_", "mha_v1 (TRT MHA)"), (r"^mha_v2_", "mha_v2 (TRT MHA, 긴 query용)"),
    (r"gemvx", "cuBLAS gemvx (M=1)"), (r"tilesize32x32", "32x32 tensor GEMM"),
    (r"__myl_bb0_\d+_(Mov|Res)", "myelin Mov/Res (KV 쓰기, reshape)"), (r"__myl", "myelin fused (LN, residual, 활성화)"),
    (r"cudaCoreGemm", "cudaCoreGemm (M=1)"), (r"masked_multihead", "mmha (디코딩용 attention)"),
    (r"weight_only|WeightOnly|fpA_intB", "INT8 weight-only GEMV"),
    (r"batchApplyPenalty|addBiasSoftMax|topK|ban_bad_words|copyNextStepIds", "샘플링 (penalty, softmax, top-k, bad words)"),
    (r"gemm|gemv", "기타 GEMM"),
]


def family(name):
    return next((g for pat, g in FAMILIES if re.search(pat, name)), "기타")


def main():
    out = []
    for v in ("large-v3", "large-v3-turbo"):
        with open(os.path.join(_paths.BENCH_DIR, "data", v, "reference.json"), encoding="utf-8") as f:
            n_tok = json.load(f)["ko"]["n_tokens"]
        for tag, pat in MARK.items():
            tool = "torchprof" if tag.startswith("trtllm") else "nsys"
            d = os.path.join(PROF, v, tag)
            rng = next(r for r in csv.DictReader(open(os.path.join(d, f"{tool}_nvtx_pushpop_trace.csv")))
                       if r["Name"].startswith("e2e:"))
            t0, t1 = int(rng["Start (ns)"]), int(rng["End (ns)"])
            rows = [r for r in csv.DictReader(open(os.path.join(d, f"{tool}_cuda_gpu_trace.csv")))
                    if t0 <= int(r["Start (ns)"]) <= t1]
            i = next(i for i, r in enumerate(rows) if re.search(pat, r["Name"]))
            agg = collections.defaultdict(lambda: [0.0, 0])
            for r in rows[i:]:
                a = agg[family(r["Name"])]
                a[0] += int(r["Duration (ns)"]) / 1e6
                a[1] += 1
            total = sum(a[0] for a in agg.values())
            out.append(f"== {v} {tag}: 디코더 커널 합 {total / n_tok:.2f} ms/토큰 ({n_tok}토큰)")
            for k, (ms, n) in sorted(agg.items(), key=lambda x: -x[1][0]):
                out.append(f"   {ms / n_tok:6.3f} ms/토큰  {n / n_tok:6.1f}회/토큰  {k}")
            for key, label in (("masked_multihead", "mmha"), ("mha_v1_", "mha_v1")):
                durs = [int(r["Duration (ns)"]) / 1e3 for r in rows[i:] if key in r["Name"]]
                if durs:
                    out.append(f"   {label} 1회 시간 us: 4분위 {[round(x, 1) for x in st.quantiles(durs, n=4)]}, "
                               f"앞 10% 평균 {st.mean(durs[:len(durs) // 10]):.1f}, 뒤 10% 평균 {st.mean(durs[-len(durs) // 10:]):.1f}")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(_paths.OUT_DIR, "kernel_families_v3.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
