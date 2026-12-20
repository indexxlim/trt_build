"""Whisper large-v3 / large-v3-turbo 처리량(RTFx). Parakeet·Cohere와 같은 오디오(LibriSpeech test-clean 512개)를
같은 batch(64)로 흘린다. Whisper 지연(batch 1)은 기존 벤치(benchmark/*/bench.py) 결과를 쓴다.

Whisper는 입력을 30초로 패딩하므로 짧은 발화가 많을수록 불리하다 (모델 구조 그대로의 비용).
로그-멜 계산도 시간에 넣는다 (세 백엔드 모두 WhisperFeatureExtractor의 torch GPU 경로).

    WHISPER_VARIANT=large-v3 CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/whisper_throughput.py --backend hf      # env cohere_asr
    WHISPER_VARIANT=large-v3 CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/whisper_throughput.py --backend ct2     # env ct2
    WHISPER_VARIANT=large-v3 CUDA_VISIBLE_DEVICES=1 python benchmark/asr_models/whisper_throughput.py --backend trtllm  # env trtllm
결과: results/<variant>/throughput/<backend>-<precision>.json
"""

import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BENCH)

if "--backend" in sys.argv and sys.argv[sys.argv.index("--backend") + 1] in ("ct2", "trtllm"):
    import torch  # noqa: F401  ct2: CUDA 12 cuBLAS/cuDNN을 먼저 로드 (benchmark/ct2/bench.py와 같음)

import numpy as np  # noqa: E402

from common import TAG, VARIANT, generation_rules, gpu_snapshot  # noqa: E402
from common_asr import SR, measure_throughput  # noqa: E402


def build(backend, batch_size):
    from transformers import WhisperFeatureExtractor, WhisperTokenizer

    fe = WhisperFeatureExtractor.from_pretrained(VARIANT)
    tok = WhisperTokenizer.from_pretrained(VARIANT)
    prompt = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"])
    eot = tok.convert_tokens_to_ids("<|endoftext|>")

    if backend == "hf":
        import torch
        import transformers
        from transformers import WhisperForConditionalGeneration

        model = WhisperForConditionalGeneration.from_pretrained(VARIANT, dtype=torch.float16).cuda().eval()

        def transcribe(audios, lang):
            feats = fe(audios, sampling_rate=SR, return_tensors="pt", device="cuda").input_features
            with torch.inference_mode():
                ids = model.generate(feats.cuda().half(), language="en", task="transcribe", num_beams=1)
            return tok.batch_decode(ids, skip_special_tokens=True)

        return transcribe, "fp16", f"conda cohere_asr (transformers {transformers.__version__}, torch {torch.__version__})"

    if backend == "ct2":
        import ctranslate2

        model = ctranslate2.models.Whisper(os.path.join(BENCH, "ct2", "models", f"whisper-{TAG}-ct2-float16"),
                                           device="cuda", compute_type="float16")

        def transcribe(audios, lang):
            import torch

            feats = fe(audios, sampling_rate=SR, return_tensors="pt", device="cuda").input_features
            sv = ctranslate2.StorageView.from_array(feats.cuda().float().contiguous())  # GPU 그대로 넘김
            res = model.generate(sv, [prompt] * len(audios), beam_size=1, max_length=448,
                                 suppress_blank=True, suppress_tokens=[-1])
            return [tok.decode(r.sequences_ids[0], skip_special_tokens=True) for r in res]

        return transcribe, "float16", f"conda ct2 (ctranslate2 {ctranslate2.__version__})"

    if backend == "trtllm":
        import tensorrt_llm
        import torch
        from tensorrt_llm.runtime import ModelRunnerCpp

        runner = ModelRunnerCpp.from_dir(
            engine_dir=os.path.join(BENCH, "trtllm", "models", f"engine_{TAG}_fp16_bs{batch_size}"),
            is_enc_dec=True, max_batch_size=batch_size, max_input_len=3000, max_output_len=448, max_beam_width=1,
            kv_cache_free_gpu_memory_fraction=0.5, cross_kv_cache_fraction=0.5)
        bad_words = [[[t] for t in generation_rules()[0]]]
        p = torch.tensor(prompt, dtype=torch.int32)

        def transcribe(audios, lang):
            feats = fe(audios, sampling_rate=SR, return_tensors="pt", device="cuda").input_features
            mel = feats.cuda().half().transpose(1, 2).contiguous()
            n = len(audios)
            lengths = torch.full((n,), mel.shape[1] // 2, dtype=torch.int32, device="cuda")
            with torch.no_grad():
                out = runner.generate(
                    batch_input_ids=[p] * n, encoder_input_features=mel, encoder_output_lengths=lengths,
                    max_new_tokens=448 - len(prompt), end_id=eot, pad_id=eot, num_beams=1,
                    bad_words_list=bad_words * n, output_sequence_lengths=True, return_dict=True)
            texts = []
            for i in range(n):
                L = int(out["sequence_lengths"][i][0])
                texts.append(tok.decode(out["output_ids"][i][0][len(prompt):L].tolist(), skip_special_tokens=True))
            return texts

        return transcribe, "fp16", f"conda trtllm (tensorrt_llm {tensorrt_llm.__version__}, torch {torch.__version__})"

    raise ValueError(backend)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("hf", "ct2", "trtllm"), required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    transcribe, precision, env = build(args.backend, args.batch_size)
    tp = measure_throughput(transcribe, args.batch_size, label=f"{TAG} {args.backend}")
    out_dir = os.path.join(BENCH, "results", TAG, "throughput")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.backend}-{precision}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"variant": VARIANT, "name": args.backend, "precision": precision, "env": env,
                   "time": datetime.datetime.now().isoformat(timespec="seconds"), **gpu_snapshot(),
                   "throughput": tp}, f, ensure_ascii=False, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
