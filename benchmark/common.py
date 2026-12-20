"""Whisper 추론 백엔드 비교용 공통 유틸 (python 3.8+, numpy만 필수).

모델은 환경 변수 WHISPER_VARIANT로 고른다: large-v3(기본) | large-v3-turbo | large-v2(이전 기록).
모든 백엔드는 data/<tag>/inputs.npz 의 같은 log-mel 입력(HF WhisperProcessor로 만든 (1, n_mels, 3000),
v3 계열은 128-mel, v2는 80-mel)과 같은 프롬프트(<|startoftranscript|><|lang|><|transcribe|><|notimestamps|>)로
greedy decoding 한다. 정답 비교 기준은 data/<tag>/reference.json (HF transformers FP32 generate 결과).
결과는 results/<tag>/에 저장한다.

    WHISPER_VARIANT=large-v3-turbo python benchmark/ct2/bench.py
"""

import datetime
import json
import os
import subprocess
import time

import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

VARIANTS = {
    "large-v3": "openai/whisper-large-v3",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
    "large-v2": "openai/whisper-large-v2",  # 2026-10 측정 기록 (README의 이전 기록)
}
DEFAULT_TAG = "large-v3"


def resolve_variant(name=None):
    """'large-v3' / 'openai/whisper-large-v3' -> ('large-v3', 'openai/whisper-large-v3')"""
    name = name or os.environ.get("WHISPER_VARIANT") or DEFAULT_TAG
    tag = name.split("/")[-1].replace("whisper-", "")
    if tag not in VARIANTS:
        raise SystemExit(f"WHISPER_VARIANT={name!r}: {list(VARIANTS)} 중 하나")
    return tag, VARIANTS[tag]


TAG, VARIANT = resolve_variant()
DATA_DIR = os.path.join(BENCH_DIR, "data", TAG)
RESULTS_DIR = os.path.join(BENCH_DIR, "results", TAG)
INPUTS = os.path.join(DATA_DIR, "inputs.npz")
REFERENCE = os.path.join(DATA_DIR, "reference.json")

SAMPLES = ("en", "ko")  # en: librispeech dummy[0] (5.9s), ko: korean_news.mp4 앞 30초

WARMUP = 2
ITERS = 10


def load_inputs():
    """{'en': {'features': (1, n_mels, 3000) float32, 'prompt': [int]}, 'ko': {...}}"""
    d = np.load(INPUTS)
    return {s: {"features": d[f"{s}_features"], "prompt": d[f"{s}_prompt"].tolist()} for s in SAMPLES}


def load_reference():
    with open(REFERENCE, encoding="utf-8") as f:
        return json.load(f)


def generation_rules(variant=VARIANT):
    """generation_config.json의 (suppress_tokens, begin_suppress_tokens, max_length).

    large-v3 계열은 config.json의 suppress_tokens가 비어 있고(generation_config.json으로 옮겨짐),
    large-v3-turbo의 config.json begin_suppress_tokens는 [220, 50256]으로 잘못 들어 있다.
    또 turbo의 config.json에는 max_length가 없어서 기본값 20이 된다(자체 구현 v1/v2가 20토큰에서 멈춤).
    transformers 4.24와 NNDF, 자체 구현 경로는 config.json을 읽으므로 이 값으로 덮어써서
    최신 transformers generate(정답)와 같은 규칙으로 디코딩한다.
    """
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(variant, "generation_config.json"), encoding="utf-8") as f:
        g = json.load(f)
    return list(g.get("suppress_tokens") or []), list(g.get("begin_suppress_tokens") or []), int(g.get("max_length") or 448)


def apply_generation_rules(config, variant=VARIANT):
    """WhisperConfig(또는 model.config)의 suppress 규칙과 max_length를 generation_config.json 값으로 덮어쓴다."""
    config.suppress_tokens, config.begin_suppress_tokens, config.max_length = generation_rules(variant)
    return config


def _sync():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _profile_once(fn, label):
    """PROFILE=nsys|cprofile 이고 PROFILE_TARGET == label 일 때 fn() 1회만 프로파일링한다.

    nsys     : `nsys profile --capture-range=cudaProfilerApi` 로 실행하면 이 구간만 기록 (NVTX range = label)
    cprofile : PROFILE_OUT/cprofile.txt 에 Python 함수별 시간 (cumtime / tottime 상위)
    """
    mode = os.environ.get("PROFILE")
    out_dir = os.environ.get("PROFILE_OUT", os.path.join(BENCH_DIR, "profiling", "out"))
    os.makedirs(out_dir, exist_ok=True)
    _sync()
    if mode == "nsys":
        import torch

        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(label)
        fn()
        _sync()
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
    elif mode == "torchprof":
        # nsys 2023.2가 CUDA 13 앱(TensorRT-LLM 1.2)의 GPU trace를 못 잡아서 torch profiler(Kineto/CUPTI)로 대신 기록.
        # 같은 프로세스의 모든 CUDA 커널(TRT-LLM C++ 포함)이 잡힌다. analyze.py가 읽는 nsys CSV 형식으로 저장.
        import csv

        import torch
        from torch.profiler import ProfilerActivity, profile, record_function

        # 실행이 짧으면(예: large-v3-turbo, E2E 약 130ms) CUPTI가 CUDA 이벤트를 하나도 넘기지 않는다(12-21 확인:
        # 1회 0개, 5회 56,785개). 그래서 여러 번 돌리고 가운데 회차 구간만 남긴다(analyze.py가 이 구간으로 거른다).
        repeat = int(os.environ.get("PROFILE_REPEAT", "3"))
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(repeat):
                with record_function(label):
                    fn()
                    _sync()
        prof.export_chrome_trace(os.path.join(out_dir, "torchprof_trace.json"))
        kernels, ranges = [], []
        for e in prof.events():
            if e.name == label and e.device_type == torch.autograd.DeviceType.CPU:
                ranges.append((int(e.time_range.start * 1000), int(e.time_range.end * 1000)))
            elif e.device_type == torch.autograd.DeviceType.CUDA:
                name = e.name
                if name.lower().startswith("memcpy") or name.lower().startswith("memset"):
                    name = f"[CUDA {name}]"
                kernels.append((int(e.time_range.start * 1000), int(e.time_range.elapsed_us() * 1000), name))
        with open(os.path.join(out_dir, "torchprof_cuda_gpu_trace.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Start (ns)", "Duration (ns)", "Name"])
            w.writerows(sorted(kernels))
        with open(os.path.join(out_dir, "torchprof_nvtx_pushpop_trace.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Start (ns)", "End (ns)", "Name"])
            rng = sorted(ranges)[len(ranges) // 2]
            w.writerow([rng[0], rng[1], label])
        with open(os.path.join(out_dir, "torchprof_cuda_api_sum.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Total Time (ns)", "Num Calls", "Name"])
            for a in prof.key_averages():
                if a.key.startswith("cu") and a.device_type == torch.autograd.DeviceType.CPU:
                    w.writerow([int(a.cpu_time_total * 1000), a.count, a.key])
    elif mode == "cprofile":
        import cProfile
        import io
        import pstats

        prof = cProfile.Profile()
        t0 = time.perf_counter()
        prof.enable()
        fn()
        _sync()
        prof.disable()
        wall = (time.perf_counter() - t0) * 1000
        buf = io.StringIO()
        buf.write(f"# {label}: wall {wall:.1f} ms (cProfile 오버헤드 포함)\n\n## sort by tottime (함수 자체 시간)\n")
        pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(30)
        buf.write("\n## sort by cumtime (하위 호출 포함)\n")
        pstats.Stats(prof, stream=buf).sort_stats("cumtime").print_stats(40)
        with open(os.path.join(out_dir, "cprofile.txt"), "w", encoding="utf-8") as f:
            f.write(buf.getvalue())
        prof.dump_stats(os.path.join(out_dir, "cprofile.pstats"))
    print(f"[profile] {mode} {label} -> {out_dir}")


def bench(fn, warmup=WARMUP, iters=ITERS, label=None):
    """fn()을 반복 실행해 wall-clock ms의 p50 / p99 / min을 돌려준다 (매 회 GPU sync).

    label: 'e2e:ko' 같은 측정 이름. PROFILE_TARGET과 같으면 warmup 뒤 1회를 프로파일링하고 반복 측정은 생략한다.
    """
    for _ in range(warmup):
        fn()
    _sync()
    if label is not None and os.environ.get("PROFILE") and os.environ.get("PROFILE_TARGET") == label:
        _profile_once(fn, label)
        return {"p50": float("nan"), "p99": float("nan"), "min": float("nan")}
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "p50": float(np.percentile(times, 50)),
        "p99": float(np.percentile(times, 99)),
        "min": float(times[0]),
    }


def cer(hyp, ref):
    """문자 단위 edit distance / len(ref) (공백 제거)."""
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    prev = list(range(len(r) + 1))
    for i, ch in enumerate(h, 1):
        cur = [i] + [0] * len(r)
        for j, cr in enumerate(r, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ch != cr))
        prev = cur
    return prev[-1] / max(len(r), 1)


def gpu_snapshot():
    """측정 당시 GPU 사용 상태 (다른 프로세스와 GPU를 공유하면 수치가 흔들리므로 같이 기록).

    other_processes: 같은 GPU에서 돌던 이 프로세스 외 compute 프로세스. 비어 있지 않으면 공유 상태에서 잰 값이다.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    q = ["nvidia-smi", "-i", visible, "--format=csv,noheader"]
    try:
        out = subprocess.check_output(q + ["--query-gpu=name,memory.used,memory.total,utilization.gpu"], text=True).strip()
        uuid = subprocess.check_output(q + ["--query-gpu=uuid"], text=True).strip()
        apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                        "--format=csv,noheader"], text=True).strip().splitlines()
        others = [f"pid {p.strip()} {m.strip()}" for g, p, m in (a.split(",") for a in apps if a)
                  if g.strip() == uuid and int(p) != os.getpid()]
    except Exception as e:  # noqa: BLE001
        out, others = f"n/a ({e})", None
    return {"gpu_index": visible, "nvidia_smi": out, "other_processes": others}


def save_result(name, precision, per_sample, extra=None):
    """per_sample: {'en': {'text', 'n_tokens', 'e2e': bench(), 'encoder': bench() | None}, 'ko': ...}"""
    if os.environ.get("PROFILE"):
        print(f"[profile] {name} {precision}: 프로파일링 실행이라 results/ 저장 생략")
        return None
    ref = load_reference()
    for s, r in per_sample.items():
        r["match_hf"] = r["text"] == ref[s]["text"]
        r["cer_vs_hf"] = cer(r["text"], ref[s]["text"])
    result = {
        "name": name,
        "precision": precision,
        "variant": VARIANT,
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        **gpu_snapshot(),
        "samples": per_sample,
        **(extra or {}),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}-{precision}.json".replace(" ", "_"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for s, r in per_sample.items():
        enc = f"enc {r['encoder']['p50']:.1f}ms | " if r.get("encoder") else ""
        print(f"[{name} {precision}] {s}: {enc}E2E p50 {r['e2e']['p50']:.1f}ms p99 {r['e2e']['p99']:.1f}ms"
              f" | {r['n_tokens']} tok | match_hf={r['match_hf']} cer={r['cer_vs_hf']:.4f}")
    print("saved", path)
    return result
