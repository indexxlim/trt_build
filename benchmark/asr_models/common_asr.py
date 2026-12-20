"""Parakeet TDT / Cohere Transcribe 벤치마크 공용 코드 (Whisper 쪽은 benchmark/common.py).

측정 두 가지:
- 지연(latency): batch 1, data/audio.npz 의 en(5.9초) / ko(30초) 오디오. Whisper 표와 같은 오디오다.
  common.bench()로 warmup 2회 뒤 10회 wall-clock(ms) p50/p99/min.
- 처리량(throughput): data/throughput_audio.npz (LibriSpeech test-clean 512개, 1.14시간)를 정해진 batch로
  끝까지 흘린 시간. RTFx = 전체 오디오 길이 / 처리 시간. 앞 2 batch로 warmup한 뒤 1회 측정.

정확도(WER)는 재지 않는다. 표에는 공개된 수치를 인용한다 (README 참고).
대신 백엔드끼리 출력이 같은지는 본다: 모델별 기준 백엔드(Parakeet=NeMo, Cohere=HF transformers)가
data/<model>/reference.json 을 쓰고, 나머지는 그 텍스트와 비교한다 (match_ref, cer_vs_ref).

결과: results/<model>/<backend>-<precision>.json
"""

import datetime
import json
import os
import sys
import time

import numpy as np

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BENCH_DIR)
from common import WARMUP, ITERS, bench, cer, gpu_snapshot  # noqa: E402,F401

DATA_DIR = os.path.join(BENCH_DIR, "data")
SR = 16000

MODELS = {
    "parakeet-tdt-0.6b-v3": "nvidia/parakeet-tdt-0.6b-v3",
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}
# Parakeet v3는 유럽 25개 언어만 지원해서 한국어 샘플은 재지 않는다
LANGS = {"parakeet-tdt-0.6b-v3": ("en",)}


def langs(model):
    return LANGS.get(model, ("en", "ko"))


def load_audio():
    d = np.load(os.path.join(DATA_DIR, "audio.npz"))
    return {k: d[k].astype(np.float32) for k in d.files}


def load_throughput_audio(n=None):
    d = np.load(os.path.join(DATA_DIR, "throughput_audio.npz"))
    clips = np.split(d["audio"].astype(np.float32), np.cumsum(d["lengths"])[:-1])
    return clips[:n] if n else clips


def reference_path(model):
    return os.path.join(DATA_DIR, model, "reference.json")


def measure_latency(model, transcribe, label=""):
    """transcribe(list[np.ndarray], lang) -> list[str]. 결과는 호스트 문자열이라 반환 시점에 GPU 작업이 끝나 있다."""
    audio = load_audio()
    out = {}
    for lang in langs(model):
        a = audio[lang]
        text = transcribe([a], lang)[0]
        out[lang] = {"text": text, "audio_sec": len(a) / SR,
                     "e2e": bench(lambda: transcribe([a], lang), label=f"e2e:{lang}")}
        print(f"[{label}] {lang} p50 {out[lang]['e2e']['p50']:.1f}ms: {text[:80]}", flush=True)
    return out


def measure_throughput(transcribe, batch_size, n=None, label=""):
    """LibriSpeech test-clean을 원래 순서대로 batch_size씩 잘라 영어로 전부 전사하는 시간."""
    clips = load_throughput_audio(n)
    batches = [clips[i:i + batch_size] for i in range(0, len(clips), batch_size)]
    for b in batches[:2]:
        transcribe(b, "en")
    texts = []
    t0 = time.perf_counter()
    for b in batches:
        texts += transcribe(b, "en")
    sec = time.perf_counter() - t0
    audio_sec = sum(len(c) for c in clips) / SR
    r = {"batch_size": batch_size, "n_clips": len(clips), "audio_sec": audio_sec, "wall_sec": sec,
         "rtfx": audio_sec / sec, "first_texts": texts[:3]}
    print(f"[{label}] throughput bs={batch_size}: {audio_sec:.0f}s audio in {sec:.2f}s -> RTFx {r['rtfx']:.1f}",
          flush=True)
    return r


def save(model, backend, precision, latency, throughput=None, extra=None, write_reference=False):
    ref_file = reference_path(model)
    if write_reference:
        os.makedirs(os.path.dirname(ref_file), exist_ok=True)
        with open(ref_file, "w", encoding="utf-8") as f:
            json.dump({k: {"text": v["text"], "backend": f"{backend}-{precision}"} for k, v in latency.items()},
                      f, ensure_ascii=False, indent=2)
        print("saved reference", ref_file)
    if os.path.exists(ref_file):
        ref = json.load(open(ref_file, encoding="utf-8"))
        for k, v in latency.items():
            if k in ref:
                v["match_ref"] = v["text"] == ref[k]["text"]
                v["cer_vs_ref"] = cer(v["text"], ref[k]["text"])
    result = {"model": model, "repo": MODELS[model], "name": backend, "precision": precision,
              "time": datetime.datetime.now().isoformat(timespec="seconds"), **gpu_snapshot(),
              "samples": latency, "throughput": throughput, **(extra or {})}
    out_dir = os.path.join(BENCH_DIR, "results", model)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{backend}-{precision}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for k, v in latency.items():
        m = f" match_ref={v.get('match_ref')} cer={v.get('cer_vs_ref', float('nan')):.4f}" if "match_ref" in v else ""
        print(f"[{backend} {precision}] {k}: E2E p50 {v['e2e']['p50']:.1f}ms p99 {v['e2e']['p99']:.1f}ms{m}")
    if throughput:
        print(f"[{backend} {precision}] RTFx {throughput['rtfx']:.1f} (bs {throughput['batch_size']})")
    print("saved", path)
    return result
