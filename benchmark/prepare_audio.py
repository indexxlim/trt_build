"""Whisper 외 모델(Parakeet TDT, Cohere Transcribe)용 원본 오디오를 만든다 (16 kHz mono float32).

- data/audio.npz              : 지연 시간 측정용. en = librispeech dummy[0] (5.9초), ko = korean_news.mp4 앞 30초.
                                Whisper 입력(data/<variant>/inputs.npz)을 만든 것과 같은 오디오다.
- data/throughput_audio.npz   : 처리량(RTFx) 측정용. LibriSpeech test-clean 앞 N개 발화(기본 512개, 약 1시간).
                                정확도 평가용이 아니라 같은 오디오를 흘려 보내는 용도이고, 크기가 커서
                                /raid/checkpoint/trt_build/data/에 두고 심볼릭 링크로 연결한다.

conda env `py311`(datasets, av, numpy)에서 한 번 실행:
    python benchmark/prepare_audio.py
"""

import argparse
import os
import sys

import numpy as np
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_inputs import KOREAN_NEWS, decode_audio  # noqa: E402

RAID_DATA = "/raid/checkpoint/trt_build/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-throughput", type=int, default=512)
    args = ap.parse_args()

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    en = np.asarray(ds[0]["audio"]["array"], dtype=np.float32)
    ko = decode_audio(KOREAN_NEWS)[: 30 * 16000].astype(np.float32)
    out = os.path.join(HERE, "data", "audio.npz")
    np.savez(out, en=en, ko=ko)
    print("saved", out, {"en_sec": len(en) / 16000, "ko_sec": len(ko) / 16000})

    ls = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True)
    clips, ids = [], []
    for row in ls:
        a = row["audio"]
        assert a["sampling_rate"] == 16000
        clips.append(np.asarray(a["array"], dtype=np.float32))
        ids.append(row["id"])
        if len(clips) == args.n_throughput:
            break
    lengths = np.array([len(c) for c in clips], dtype=np.int64)
    os.makedirs(RAID_DATA, exist_ok=True)
    raid_path = os.path.join(RAID_DATA, f"librispeech_test_clean_{len(clips)}.npz")
    np.savez(raid_path, audio=np.concatenate(clips), lengths=lengths, ids=np.array(ids))
    link = os.path.join(HERE, "data", "throughput_audio.npz")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(raid_path, link)
    print("saved", raid_path, "->", link, {"n": len(clips), "hours": lengths.sum() / 16000 / 3600,
                                           "mean_sec": lengths.mean() / 16000, "max_sec": lengths.max() / 16000})


if __name__ == "__main__":
    main()
