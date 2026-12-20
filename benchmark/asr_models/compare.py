"""Parakeet / Cohere 표, Whisper 처리량 표, 모델 종합 Top-5 표를 markdown으로 출력한다.

    python benchmark/asr_models/compare.py > benchmark/results/ASR_MODELS.md

Top-5 기준: 공개 영어 WER(Open ASR Leaderboard)로 정확도 구간을 나누고(< 6%, 6~8%, >= 8%),
같은 구간 안에서는 우리 A100에서 잰 처리량(RTFx)이 높은 순. 모델마다 가장 빠른 백엔드 한 줄.
"""

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
PUB = json.load(open(os.path.join(HERE, "published_accuracy.json"), encoding="utf-8"))
LB = PUB["open_asr_leaderboard"]["rows"]
FLEURS = PUB["fleurs_korean"]["rows"]

BACKEND_NAMES = {
    "nemo": "NeMo", "hf_transformers": "HF transformers", "fast_gpu_asr": "fast-gpu-asr",
    "ctranslate2": "CTranslate2", "tensorrt_llm": "TensorRT-LLM", "nndf_port_trt_kv_graph": "custom TRT v2",
    "nndf_port_trt_kv": "custom TRT v1", "nndf_trt_nonkv": "NNDF (non-KV)",
    "torch_compile_torch_tensorrt_enc": "Torch-TensorRT", "hf": "HF transformers", "ct2": "CTranslate2",
    "trtllm": "TensorRT-LLM",
}
MODEL_ORDER = ["parakeet-tdt-0.6b-v3", "cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"]
REPO = {"parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3", "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
        "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
        "large-v3": "openai/whisper-large-v3", "large-v3-turbo": "openai/whisper-large-v3-turbo"}


def load(pattern):
    rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(pattern))]
    for r in rows:
        if r.get("other_processes"):
            print(f"> 주의: {r.get('model', r.get('variant'))} {r['name']} {r['precision']}는 다른 프로세스와 GPU를 공유한 채 측정됨"
                  f" ({', '.join(r['other_processes'])})\n")
    return rows


def ms(r, lang):
    s = r.get("samples", {}).get(lang)
    return s["e2e"]["p50"] if s else None


def fmt(x, nd=1):
    return "–" if x is None else f"{x:,.{nd}f}"


def model_tables():
    best = {}
    for m in MODEL_ORDER:
        rows = load(os.path.join(RES, m, "*.json"))
        if not rows:
            continue
        ref = next((r for r in rows if r["samples"][next(iter(r["samples"]))].get("match_ref") is not None
                    and "write" not in r), None)
        print(f"\n### {m}\n")
        print("| 백엔드 | 정밀도 | EN 5.9초 p50 (ms) | KO 30초 p50 (ms) | 처리량 RTFx (bs 64) | 기준 출력과 |")
        print("|---|---|---:|---:|---:|---|")
        for r in sorted(rows, key=lambda r: -r["throughput"]["rtfx"]):
            same = all(s.get("match_ref", True) for s in r["samples"].values())
            cers = [s.get("cer_vs_ref", 0) for s in r["samples"].values()]
            print(f"| {BACKEND_NAMES.get(r['name'], r['name'])} | {r['precision']} | {fmt(ms(r, 'en'))} | {fmt(ms(r, 'ko'))} "
                  f"| {fmt(r['throughput']['rtfx'])} | {'같음' if same else f'CER {max(cers):.4f}'} |")
        top = max(rows, key=lambda r: r["throughput"]["rtfx"])
        best[m] = {"backend": f"{BACKEND_NAMES.get(top['name'], top['name'])} {top['precision']}",
                   "en": ms(top, "en"), "ko": ms(top, "ko"), "rtfx": top["throughput"]["rtfx"]}
    return best


def whisper_tables():
    best = {}
    for v in ("large-v3", "large-v3-turbo"):
        lat = [r for r in load(os.path.join(RES, v, "*.json")) if r.get("samples")]
        tp = load(os.path.join(RES, v, "throughput", "*.json"))
        if not tp:
            continue
        print(f"\n### whisper-{v} 처리량 (지연은 results/{v}/RESULTS.md)\n")
        print("| 백엔드 | 정밀도 | 처리량 RTFx (bs 64) |")
        print("|---|---|---:|")
        for r in sorted(tp, key=lambda r: -r["throughput"]["rtfx"]):
            print(f"| {BACKEND_NAMES.get(r['name'], r['name'])} | {r['precision']} | {fmt(r['throughput']['rtfx'])} |")
        fast = min((r for r in lat if all(s.get("match_hf", True) for s in r["samples"].values())),
                   key=lambda r: ms(r, "en"))
        top = max(tp, key=lambda r: r["throughput"]["rtfx"])
        best[v] = {"backend": f"지연 {BACKEND_NAMES.get(fast['name'], fast['name'])} {fast['precision']} / "
                              f"처리량 {BACKEND_NAMES.get(top['name'], top['name'])} {top['precision']}",
                   "en": ms(fast, "en"), "ko": ms(fast, "ko"), "rtfx": top["throughput"]["rtfx"]}
    return best


def tier(wer):
    return 0 if wer < 6 else (1 if wer < 8 else 2)


def top5(best):
    rows = []
    for m, b in best.items():
        repo = REPO[m]
        wer = LB[repo]["avg_wer"]
        rows.append((tier(wer), -b["rtfx"], m, repo, wer, FLEURS.get(repo), b))
    rows.sort()
    print("\n### 종합 Top-5\n")
    print("정렬: 공개 영어 WER 구간(< 6% / 6~8% / ≥ 8%) 안에서 A100 처리량이 높은 순. 모델마다 가장 빠른 백엔드 한 줄.\n")
    print("| 순위 | 모델 | 영어 평균 WER % (리더보드) | 한국어 CER % (FLEURS) | EN p50 (ms) | KO p50 (ms) | RTFx (bs 64) | 백엔드 |")
    print("|---:|---|---:|---:|---:|---:|---:|---|")
    for i, (_, _, m, repo, wer, ko, b) in enumerate(rows[:5], 1):
        kos = f"{ko:.2f}" if isinstance(ko, (int, float)) else ("미지원" if ko and "지원" in ko else "–")
        print(f"| {i} | {repo} | {wer:.2f} | {kos} | {fmt(b['en'])} | {fmt(b['ko'])} | {fmt(b['rtfx'])} | {b['backend']} |")
    lb = PUB["open_asr_leaderboard"]
    print(f"\n정확도 출처: Open ASR Leaderboard {lb['version']} English short-form 9개 세트 평균 WER ({lb['retrieved']} 확인), "
          f"한국어는 Cohere Transcribe 2.0 모델 카드의 FLEURS CER (Cohere 자체 측정). 속도는 이 저장소에서 A100 80GB 1장으로 잰 값.")


if __name__ == "__main__":
    best = model_tables()
    best.update(whisper_tables())
    top5(best)
