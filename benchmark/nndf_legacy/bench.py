"""NNDF 레거시 경로 + HF 기준선 벤치 (conda env `trt86`).

backends
  hf       : HF transformers generate (use_cache=True)                       -- 기준선
  torchtrt : torch.compile(encoder, backend="torch_tensorrt") + HF FP16 decoder (Torch-TensorRT 1.4.0)
  nndf   : TensorRT OSS demo/HuggingFace(NNDF) 기반 non-KV 엔진 (opset 12)  -- Whisper/trt.py
  trtkv  : NNDF 레거시를 opset 17 + KV cache로 포팅한 엔진                   -- Whisper/trt_kv.py
  trtkv2 : trtkv + 정적 shape + GPU greedy 루프 + CUDA graph (같은 TRT 8.6)  -- Whisper/trt_kv.py

엔진은 notebooks/models/<variant>/ 아래에 둔다(없으면 여기서 export + build).
nndf 엔진 빌드는 v1 노트북(git 74f9c1c notebooks/whisper2.ipynb cell 14, 16)의 흐름을 그대로 옮긴 것이다.
v3 계열은 config.json에 suppress 규칙이 없어서 generation_config.json 값으로 덮어쓴다(common.apply_generation_rules).

    CUDA_VISIBLE_DEVICES=0 python benchmark/nndf_legacy/bench.py --backend all --precision fp16
    WHISPER_VARIANT=large-v3-turbo CUDA_VISIBLE_DEVICES=0 python benchmark/nndf_legacy/bench.py --backend all
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # trt_build
sys.path[:0] = [os.path.dirname(HERE), ROOT, os.path.join(ROOT, "archived_models")]

import torch  # noqa: E402

from common import VARIANT, apply_generation_rules, bench, load_inputs, save_result  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "notebooks", "models", VARIANT)


def load_model():
    """HF 모델 (FP32, CPU). suppress 규칙은 generation_config.json 값으로."""
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(VARIANT).eval()
    apply_generation_rules(model.config)
    return model


def load_config(**kwargs):
    from transformers import WhisperConfig

    return apply_generation_rules(WhisperConfig.from_pretrained(VARIANT, **kwargs))


def run_hf(inputs, fp16):
    model = load_model().cuda()
    dtype = torch.float16 if fp16 else torch.float32
    model.to(dtype)
    per_sample = {}
    for s, x in inputs.items():
        feats = torch.from_numpy(x["features"]).cuda().to(dtype)
        prompt = x["prompt"]
        forced = [(i, t) for i, t in enumerate(prompt[1:], 1)]

        def gen():
            with torch.no_grad():
                return model.generate(feats, forced_decoder_ids=forced, max_length=448, num_beams=1, use_cache=True)[0]

        ids = gen().tolist()
        enc = bench(lambda: model.model.encoder(feats))
        per_sample[s] = {"text": decode(ids), "n_tokens": len(ids) - len(prompt), "encoder": enc, "e2e": bench(gen, label=f"e2e:{s}")}
    return per_sample


def run_torchtrt(inputs, fp16):
    """torch.compile(backend="torch_tensorrt") — Torch-TensorRT 1.4.0 (당시 이름은 "tensorrt"가 아니라 "torch_tensorrt").

    - 인코더만 컴파일. 디코더는 KV cache 길이가 매 step 바뀌어 정적 shape만 지원하는 1.4.0에서는 step마다 재컴파일됨
      (whisper-tiny 측정: 첫 실행 1165s, 두 번째 실행 78.8s, 그래프 171개) -> large-v2에서는 사용 불가로 제외.
    - 1.4.0은 .half() 모델에서 dtype assert가 나므로 인코더는 FP32 모델 + enabled_precisions={fp32, fp16}로 TRT 내부 FP16.
    - 미지원 op(aten.mm/bmm, softmax 구성 op, var_mean, erf 등)는 PyTorch로 fallback (README 참고).
    """
    import time

    import torch_tensorrt  # noqa: F401  dynamo backend 등록

    # large-v2(32층)는 미지원 op로 잘게 쪼개진 그래프를 다시 합치는 torch.fx fuser(dfs_find_cycle)가
    # 기본 재귀 한도(1000)에서 RecursionError -> 인코더 전체가 PyTorch FP32로 fallback 된다. 한도를 올려 우회.
    sys.setrecursionlimit(100000)
    model = load_model().cuda()
    dtype = torch.float16 if fp16 else torch.float32
    model.model.decoder.to(dtype)
    model.proj_out.to(dtype)
    precisions = {torch.float, torch.half} if fp16 else {torch.float}
    compiled = torch.compile(model.model.encoder, backend="torch_tensorrt", options={"enabled_precisions": precisions})

    class Encoder(torch.nn.Module):
        def __init__(self, inner, compiled_fn):
            super().__init__()
            self.inner = inner
            self.compiled_fn = compiled_fn

        def forward(self, input_features, **kwargs):
            out = self.compiled_fn(input_features.float(), **kwargs)
            out.last_hidden_state = out.last_hidden_state.to(dtype)
            return out

    model.model.encoder = Encoder(model.model.encoder, compiled)
    per_sample, compile_sec = {}, None
    for s, x in inputs.items():
        feats = torch.from_numpy(x["features"]).cuda().to(dtype)
        prompt = x["prompt"]
        forced = [(i, t) for i, t in enumerate(prompt[1:], 1)]

        def gen():
            with torch.no_grad():
                return model.generate(feats, forced_decoder_ids=forced, max_length=448, num_beams=1, use_cache=True)[0]

        t0 = time.time()
        ids = gen().tolist()
        compile_sec = compile_sec or time.time() - t0
        enc = bench(lambda: model.model.encoder(feats))
        per_sample[s] = {"text": decode(ids), "n_tokens": len(ids) - len(prompt), "encoder": enc, "e2e": bench(gen, label=f"e2e:{s}")}
    per_sample["_compile_sec"] = compile_sec
    return per_sample


def build_nndf(meta, enc_path, dec_path):
    """v1 노트북 cell 14, 16: HF -> ONNX(opset 12, CPU FP32) -> NNDF TRT 엔진 (preview feature 포함)."""
    from polygraphy.backend.trt import Profile
    from tensorrt import PreviewFeature

    from Whisper.export import (WhisperDecoderONNXFile, WhisperDecoderTorchFile, WhisperEncoderONNXFile,
                                WhisperEncoderTorchFile)
    from Whisper.WhisperModelConfig import WhisperModelTRTConfig

    model = load_model()
    cfg = model.config
    name = WhisperModelTRTConfig().get_metadata_string(meta._replace(precision=meta.precision._replace(fp16=False)))
    # 인코더와 디코더를 다른 폴더에 둔다. NNDF ONNX 후처리(NNDF/tensorrt_utils.py process_onnx)는 입력 ONNX가 있는
    # 폴더의 파일을 모두 지우고 다시 쓰므로, 같은 폴더면 디코더 처리 때 인코더 ONNX가 지워진다.
    onnx_dir = os.path.join(MODEL_DIR, "onnx")
    enc_onnx = os.path.join(onnx_dir, "encoder", name + "-encoder.onnx")
    dec_onnx = os.path.join(onnx_dir, "decoder", name + "-decoder-with-lm-head.onnx")
    for p in (enc_onnx, dec_onnx):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    os.makedirs(os.path.dirname(enc_path), exist_ok=True)
    if not (os.path.exists(enc_onnx) and os.path.exists(dec_onnx)):
        WhisperEncoderTorchFile(model, meta).as_onnx_model(enc_onnx, force_overwrite=True)
        WhisperDecoderTorchFile(model, meta).as_onnx_model(dec_onnx, force_overwrite=True)
    max_len = WhisperModelTRTConfig.MAX_SEQUENCE_LENGTH[VARIANT]
    dec_profile = Profile()
    dec_profile.add("input_ids", min=(1, 1), opt=(1, max_len // 2), max=(1, max_len))
    dec_profile.add("encoder_hidden_states", min=(1, 1, cfg.d_model), opt=(1, cfg.max_source_positions, cfg.d_model),
                    max=(1, cfg.max_source_positions, cfg.d_model))
    enc_profile = Profile()
    enc_profile.add("input_features", min=(1, cfg.num_mel_bins, 3000), opt=(1, cfg.num_mel_bins, 3000),
                    max=(1, cfg.num_mel_bins, 3000))
    preview = [PreviewFeature.DISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805, PreviewFeature.FASTER_DYNAMIC_SHAPES_0805]
    WhisperEncoderONNXFile(enc_onnx, meta).as_trt_engine(enc_path, force_overwrite=True, profiles=[enc_profile],
                                                         preview_features=preview)
    WhisperDecoderONNXFile(dec_onnx, meta).as_trt_engine(dec_path, force_overwrite=True, profiles=[dec_profile],
                                                         preview_features=preview)


def run_nndf(inputs, fp16):
    """v1 노트북과 같은 NNDF non-KV 엔진 + HF greedy_search."""
    from transformers.generation_logits_process import (
        ForceTokensLogitsProcessor, LogitsProcessorList, SuppressTokensAtBeginLogitsProcessor,
        SuppressTokensLogitsProcessor,
    )
    from transformers.generation_stopping_criteria import MaxLengthCriteria, StoppingCriteriaList

    from NNDF.networks import NetworkMetadata, Precision
    from Whisper.export import WhisperDecoderTRTEngine, WhisperEncoderTRTEngine
    from Whisper.trt import WhisperTRTDecoder, WhisperTRTEncoder
    from Whisper.WhisperModelConfig import WhisperMetadata, WhisperModelTRTConfig

    meta = NetworkMetadata(variant=VARIANT, precision=Precision(fp16=fp16), other=WhisperMetadata(kv_cache=False))
    name = WhisperModelTRTConfig().get_metadata_string(meta)  # 예: Whisper-large-v3-fp16
    engine_dir = os.path.join(MODEL_DIR, "tensorrt")
    enc_path = os.path.join(engine_dir, f"{name}-encoder.onnx-bs1.engine")
    dec_path = os.path.join(engine_dir, f"{name}-decoder-with-lm-head.onnx-bs1.engine")
    if not (os.path.exists(enc_path) and os.path.exists(dec_path)):
        build_nndf(meta, enc_path, dec_path)

    config = load_config(use_cache=False)
    encoder = WhisperTRTEncoder(WhisperEncoderTRTEngine(enc_path, meta), meta, config, batch_size=1)
    decoder = WhisperTRTDecoder(WhisperDecoderTRTEngine(dec_path, meta), meta, config, batch_size=1, num_beams=1)

    start = torch.full((1, 1), config.decoder_start_token_id, dtype=torch.int32, device="cuda")
    stopping = StoppingCriteriaList([MaxLengthCriteria(448)])
    per_sample = {}
    for s, x in inputs.items():
        feats = torch.from_numpy(x["features"]).cuda()
        prompt = x["prompt"]
        processors = LogitsProcessorList([
            SuppressTokensLogitsProcessor(config.suppress_tokens),
            SuppressTokensAtBeginLogitsProcessor(config.begin_suppress_tokens, len(prompt)),
            ForceTokensLogitsProcessor([(i, t) for i, t in enumerate(prompt[1:], 1)]),
        ])

        def gen():
            with torch.no_grad():
                hidden = encoder(input_features=feats)
                decoder.set_encoder_hidden_states_for_inference_cycle(hidden)
                return decoder.greedy_search(input_ids=start, encoder_hidden_states=hidden,
                                             stopping_criteria=stopping, logits_processor=processors, use_cache=False)[0]

        ids = gen().tolist()
        enc = bench(lambda: encoder(input_features=feats))
        per_sample[s] = {"text": decode(ids), "n_tokens": len(ids) - len(prompt), "encoder": enc, "e2e": bench(gen, label=f"e2e:{s}")}
    encoder.release()
    decoder.release()
    return per_sample


def run_trtkv(inputs, fp16):
    from Whisper import trt_kv

    config = load_config()
    onnx_dir = os.path.join(MODEL_DIR, f"onnx-kv-opset{trt_kv.ONNX_OPSET}")
    enc_onnx = os.path.join(onnx_dir, "encoder", "encoder-crosskv.onnx")
    dec_onnx = os.path.join(onnx_dir, "decoder", "decoder-kv.onnx")
    if not (os.path.exists(enc_onnx) and os.path.exists(dec_onnx)):
        trt_kv.export_onnx(load_model(), enc_onnx, dec_onnx)
    enc_path, dec_path = trt_kv.build_whisper_engines(
        config, enc_onnx, dec_onnx, os.path.join(MODEL_DIR, f"tensorrt-kv-opset{trt_kv.ONNX_OPSET}"), fp16=fp16)

    runner = trt_kv.WhisperTRTKV(enc_path, dec_path, config)
    per_sample = {}
    for s, x in inputs.items():
        feats = torch.from_numpy(x["features"]).cuda()
        prompt = x["prompt"]
        ids = runner.generate(feats, prompt)
        enc = bench(lambda: runner.encode(feats))
        per_sample[s] = {"text": decode(ids), "n_tokens": len(ids) - len(prompt), "encoder": enc,
                         "e2e": bench(lambda: runner.generate(feats, prompt), label=f"e2e:{s}")}
    return per_sample


def run_trtkv2(inputs, fp16):
    """trtkv v2: 정적 shape 디코더 + GPU greedy 루프 + CUDA graph (Whisper/trt_kv.py WhisperTRTKVGraph)."""
    from Whisper import trt_kv

    config = load_config()
    onnx_dir = os.path.join(MODEL_DIR, f"onnx-kv-opset{trt_kv.ONNX_OPSET}")
    enc_onnx = os.path.join(onnx_dir, "encoder", "encoder-crosskv.onnx")
    dec_onnx_dyn = os.path.join(onnx_dir, "decoder", "decoder-kv.onnx")
    dec_onnx = os.path.join(onnx_dir, "decoder-static", "decoder-static.onnx")
    if not (os.path.exists(enc_onnx) and os.path.exists(dec_onnx)):
        model = load_model()
        if not os.path.exists(enc_onnx):
            trt_kv.export_onnx(model, enc_onnx, dec_onnx_dyn)
        trt_kv.export_decoder_static_onnx(model, dec_onnx)
    engine_dir = os.path.join(MODEL_DIR, f"tensorrt-kv-opset{trt_kv.ONNX_OPSET}")
    enc_path, _ = trt_kv.build_whisper_engines(config, enc_onnx, dec_onnx_dyn, engine_dir, fp16=fp16)
    dec_path = trt_kv.build_decoder_static_engine(config, dec_onnx, engine_dir, fp16=fp16,
                                                  opt_level=int(os.environ.get("TRT_OPT_LEVEL", "3")))

    runner = trt_kv.WhisperTRTKVGraph(enc_path, dec_path, config)
    per_sample = {}
    for s, x in inputs.items():
        feats = torch.from_numpy(x["features"]).cuda()
        prompt = x["prompt"]
        ids = runner.generate(feats, prompt)
        enc = bench(lambda: runner.encode(feats))
        per_sample[s] = {"text": decode(ids), "n_tokens": len(ids) - len(prompt), "encoder": enc,
                         "e2e": bench(lambda: runner.generate(feats, prompt), label=f"e2e:{s}")}
    return per_sample


_tokenizer = None


def decode(ids):
    """tokenizer.json을 tokenizers로 직접 읽는다. transformers 4.24의 WhisperTokenizer는 v3의
    added_tokens.json(timestamp 토큰 <|0.02|> = 50366 등)을 'Wrong index'로 거부한다."""
    global _tokenizer
    if _tokenizer is None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        _tokenizer = Tokenizer.from_file(hf_hub_download(VARIANT, "tokenizer.json"))
    return _tokenizer.decode(ids, skip_special_tokens=True)


BACKENDS = {"hf": ("hf_transformers", run_hf), "torchtrt": ("torch_compile_torch_tensorrt_enc", run_torchtrt), "nndf": ("nndf_trt_nonkv", run_nndf), "trtkv": ("nndf_port_trt_kv", run_trtkv), "trtkv2": ("nndf_port_trt_kv_graph", run_trtkv2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=list(BACKENDS) + ["all"], default="all")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    args = ap.parse_args()

    inputs = load_inputs()
    for key in (BACKENDS if args.backend == "all" else [args.backend]):
        name, fn = BACKENDS[key]
        per_sample = fn(inputs, args.precision == "fp16")
        extra = {"env": "conda trt86 (py3.8, torch 2.0.1, TRT 8.6.1, transformers 4.24, torch-tensorrt 1.4.0)"}
        if "_compile_sec" in per_sample:
            extra["first_run_incl_compile_sec"] = per_sample.pop("_compile_sec")
        save_result(name, args.precision, per_sample, extra=extra)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
