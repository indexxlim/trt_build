"""공통 입력(data/<tag>/inputs.npz)과 HF 기준 결과(data/<tag>/reference.json)를 만든다. variant마다 한 번 실행한다.

v3 계열(128-mel, generation_config.json의 suppress 규칙)은 transformers 4.24로는 정답을 만들 수 없어서
최신 transformers가 있는 env에서 만든다. 2026-12-17에는 conda env `py311`(transformers 4.55.2, torch 2.7.1, av, datasets)로 만들었다:
    WHISPER_VARIANT=large-v3       CUDA_VISIBLE_DEVICES=0 python benchmark/prepare_inputs.py
    WHISPER_VARIANT=large-v3-turbo CUDA_VISIBLE_DEVICES=0 python benchmark/prepare_inputs.py
(large-v2 파일은 2026-10에 transformers 4.24로 만든 것이다.)
"""

import io
import itertools
import json
import os
import sys

import av
import numpy as np
import torch
from datasets import load_dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_DIR, INPUTS, REFERENCE, VARIANT  # noqa: E402

KOREAN_NEWS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "korean_news.mp4")


def decode_audio(path, sr=16000):
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sr)
    buf = io.BytesIO()
    with av.open(path, metadata_errors="ignore") as c:
        for frame in itertools.chain(c.decode(audio=0), [None]):
            for f in resampler.resample(frame):
                buf.write(f.to_ndarray())
    return np.frombuffer(buf.getbuffer(), dtype=np.int16).astype(np.float32) / 32768.0


def main():
    variant, inputs_path, reference_path = VARIANT, INPUTS, REFERENCE
    processor = WhisperProcessor.from_pretrained(variant)
    tok = processor.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(variant).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    audio = {"en": np.asarray(ds[0]["audio"]["array"], dtype=np.float32), "ko": decode_audio(KOREAN_NEWS)[: 30 * 16000]}

    arrays, reference = {}, {}
    for s, lang in [("en", "en"), ("ko", "ko")]:
        feats = processor(audio[s], sampling_rate=16000, return_tensors="pt").input_features
        forced = processor.get_decoder_prompt_ids(language=lang, task="transcribe", no_timestamps=True)
        prompt = [model.config.decoder_start_token_id] + [t for _, t in forced]
        with torch.no_grad():
            ids = model.generate(feats.to(device), forced_decoder_ids=forced, max_length=448, num_beams=1)[0]
        text = tok.decode(ids, skip_special_tokens=True)
        # EOT 포함 개수. 버전마다 출력 형식이 달라서(4.24: 프롬프트+EOT 포함, 4.46: 프롬프트만 포함,
        # 4.55: 둘 다 없음) 앞의 프롬프트와 EOT를 빼고 직접 센다
        gen = ids.tolist()
        if gen[: len(prompt)] == prompt:
            gen = gen[len(prompt):]
        n_tokens = len([t for t in gen if t != tok.eos_token_id]) + 1
        arrays[f"{s}_features"] = feats.numpy().astype(np.float32)
        arrays[f"{s}_prompt"] = np.array(prompt, dtype=np.int64)
        reference[s] = {"text": text, "n_tokens": n_tokens, "audio_sec": len(audio[s]) / 16000}
        print(s, reference[s])

    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(inputs_path, **arrays)
    with open(reference_path, "w", encoding="utf-8") as f:
        json.dump(reference, f, ensure_ascii=False, indent=2)
    print("saved", inputs_path, reference_path)


if __name__ == "__main__":
    main()
