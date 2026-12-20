"""fast-gpu-asr AED 런타임으로 돌리는 Whisper 벤치 (conda env `fast_gpu_asr`). 결과는 비교표가 아니라 experiments/out/에 둔다.

    python benchmark/fast_gpu_asr/export.py                    # 엔진 빌드 (variant마다 한 번)
    CUDA_VISIBLE_DEVICES=0 python benchmark/fast_gpu_asr/bench.py
    (WHISPER_VARIANT=large-v3-turbo 로 모델 선택, 기본 large-v3)

인코더 엔진은 여기서 직접 실행하고(같은 HF log-mel 입력), 디코딩은 fast-gpu-asr의
`AEDGreedyDecoder`(cross-K/V 엔진 + KV cache step 엔진, 8 step 단위 CUDA graph, GPU argmax)가 한다.
TensorRT-LLM 예제처럼 plain greedy라서 HF의 suppress_tokens 규칙은 적용하지 않는다.
"""

import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = str(HERE.parent)
# benchmark/를 맨 뒤에 넣는다: 앞에 두면 이 폴더(fast_gpu_asr/)가 패키지 이름과 겹친다
sys.path.append(str(HERE.parent))

import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402
import tensorrt as trt  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from fast_gpu_asr.decoder.aed_decoder import AEDGreedyDecoder  # noqa: E402
from fast_gpu_asr.tensorrt_plugins import load_tensorrt_plugins  # noqa: E402
from fast_gpu_asr.utils import get_engine  # noqa: E402

from common import TAG, bench, load_inputs, save_result  # noqa: E402

MODEL_DIR = HERE / "models" / f"whisper-{TAG}-fp16"


def cp_dtype(engine, name):
    return cp.dtype(trt.nptype(engine.get_tensor_dtype(name)))


class EncoderRunner:
    """(1, 80, 3000) float32 host log-mel -> (1, 1500, 1280) GPU 인코더 출력."""

    def __init__(self, path, stream):
        self.stream = stream
        self.engine = get_engine(path)
        self.ctx = self.engine.create_execution_context()
        self.inp = cp.empty(tuple(self.engine.get_tensor_shape("input_features")),
                            cp_dtype(self.engine, "input_features"))
        self.out = cp.empty(tuple(self.engine.get_tensor_shape("encoder_output")),
                            cp_dtype(self.engine, "encoder_output"))
        self.ctx.set_tensor_address("input_features", self.inp.data.ptr)
        self.ctx.set_tensor_address("encoder_output", self.out.data.ptr)

    def __call__(self, features):
        self.inp.set(np.ascontiguousarray(features, dtype=self.inp.dtype), stream=self.stream)
        if not self.ctx.execute_async_v3(self.stream.ptr):
            raise RuntimeError("encoder execution failed")
        return self.out


def main():
    model_dir = MODEL_DIR
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)
    device = cp.cuda.Device(0)
    with device:
        load_tensorrt_plugins()
        stream = cp.cuda.Stream(null=False, non_blocking=True)
        encoder = EncoderRunner(model_dir / "encoder.engine", stream)
        decoder = AEDGreedyDecoder(
            model_dir / "cross_kv.engine",
            {cfg["cache_capacity"]: model_dir / f"decoder_{cfg['cache_capacity']}.engine"},
            cfg["n_layers"], cfg["n_heads"], cfg["n_heads"], cfg["head_dim"],
            cfg["max_positions"], cfg["eos_id"], device, stream)
        frames = encoder.out.shape[1]
        lengths = cp.full((1,), frames, dtype=cp.int32)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    per_sample = {}
    for s, x in load_inputs().items():
        feats, prompt = x["features"], x["prompt"]

        def gen():
            with device, stream:
                out = encoder(feats)
                return decoder.decode_batches(iter([(out, lengths)]), prompt)[0]  # 프롬프트, EOT 제외

        def enc():
            with device, stream:
                encoder(feats)
                stream.synchronize()

        ids = gen()
        per_sample[s] = {
            "text": tok.decode(ids, skip_special_tokens=True),
            "n_tokens": len(ids) + 1,  # 다른 백엔드와 같이 EOT 포함
            "encoder": bench(enc),
            "e2e": bench(gen, label=f"e2e:{s}"),
        }

    result = save_result("fast_gpu_asr", "fp16", per_sample, extra={
        "env": f"conda fast_gpu_asr (py{sys.version_info.major}.{sys.version_info.minor}, "
               f"fast-gpu-asr {version('fast-gpu-asr')}, TensorRT {trt.__version__}, cupy {cp.__version__})",
        "note": "Whisper는 fast-gpu-asr 미지원 -> AED 런타임/decode attention 플러그인에 맞춰 직접 export "
                "(head_dim 64 -> 128 zero padding)",
    })
    # 비교표(results/<variant>/)에는 넣지 않기로 했다 (TensorRT 기반이라 custom TRT/TRT-LLM과 겹침). 기록만 남긴다.
    if result is not None:
        src = os.path.join(BENCH, "results", TAG, "fast_gpu_asr-fp16.json")
        dst = os.path.join(BENCH, "experiments", "out", f"fast_gpu_asr_{TAG}-fp16.json")
        os.replace(src, dst)
        print("moved ->", dst)


if __name__ == "__main__":
    main()
