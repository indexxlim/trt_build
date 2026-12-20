"""Whisper large-v2 -> fast-gpu-asr AED TensorRT 엔진 (conda env `fast_gpu_asr`).

    python benchmark/fast_gpu_asr/export.py                                 # -> models/whisper-large-v3-fp16/
    WHISPER_VARIANT=large-v3-turbo python benchmark/fast_gpu_asr/export.py  # -> models/whisper-large-v3-turbo-fp16/
    (large-v2도 된다. 층 수, mel bin 수, vocab, EOS는 HF config에서 읽는다)

fast-gpu-asr 0.3.0은 Whisper를 지원하지 않는다. 대신 Cohere Transcribe용 AED 런타임
(`fast_gpu_asr.decoder.aed_decoder.AEDGreedyDecoder`)과 decode attention 플러그인
(`decode_attention`, `decode_self_attention`)이 모델에 묶여 있지 않아서, 그 런타임이 받는 형식
(cross-K/V 엔진 + KV cache 1-token step 엔진)으로 Whisper를 직접 export한다.
구조는 `fast_gpu_asr/export/model/cohere/decoder.py`와 `export_cohere.py`를 따랐다.

- 인코더: (1, 80, 3000) log-mel -> (1, 1500, 1280). 기존 백엔드와 같은 HF log-mel을 그대로 받는다.
- cross-K/V: 인코더 출력 -> 32층의 cross keys/values.
- decoder step: 토큰 1개, self-attention cache는 플러그인이 제자리에서 갱신, logits만 내보내고 argmax는 런타임 CUDA 커널.

플러그인은 head_dim=128만 지원하고 Whisper large-v2는 64(1280/20)다. 그래서 q/k/v projection 가중치를
head마다 0으로 128까지 늘리고, out_proj에는 0 열을 붙이고, q에 sqrt(2)를 곱한다(플러그인 scale 1/sqrt(128) ->
Whisper의 1/sqrt(64)). 내적과 출력은 수식상 같고, attention이 읽는 KV 양만 2배가 된다.
LayerNorm은 FP16 overflow를 피하려고 FP32로 계산한다(experiments/의 LayerNorm FP16 overflow 실험 참고).
"""

import argparse
import glob
import json
import math
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from fast_gpu_asr.constants import (
    DECODE_ATTENTION_PLUGIN_NAME,
    DECODE_SELF_ATTENTION_PLUGIN_NAME,
    ONNX_OPSET_VERSION,
    TENSORRT_PLUGIN_NAMESPACE,
)
from fast_gpu_asr.export.export_utils import build_tensorrt_engine

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))  # benchmark/ (맨 뒤: 이 폴더 이름이 fast_gpu_asr 패키지와 겹치므로)
from common import TAG, VARIANT  # noqa: E402
PLUGIN_HEAD_DIM = 128
N_FRAMES = 1500  # 30초 입력의 인코더 출력 길이
MAX_POSITIONS = 448  # HF max_length, 프롬프트 포함


def kv_names(prefix, n_layers):
    return [f"{prefix}_{kind}_{i}" for i in range(n_layers) for kind in ("keys", "values")]


# --- 플러그인 op (fast_gpu_asr/export/model/cohere/decoder.py와 같은 정의) ---------------------------------

def update_cache(cache, update, write_indices):
    for row, start in enumerate(write_indices.tolist()):
        cache[row, :, start : start + update.shape[2]] = update[row]
    return cache


def sdpa(q, k, v, mask=None):
    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.attention(q, k, v, attn_mask=mask)[0]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def decode_attention(query, keys, values, lengths):
    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic(
            DECODE_ATTENTION_PLUGIN_NAME, (query, keys, values, lengths),
            {"plugin_namespace": TENSORRT_PLUGIN_NAMESPACE},
            dtype=query.dtype, shape=query.shape, version=ONNX_OPSET_VERSION)
    positions = torch.arange(keys.shape[2], dtype=lengths.dtype, device=keys.device)
    mask = (positions[None, :] < lengths[:, None])[:, None, None, :]
    # eager 확인용: 플러그인과 같은 1/sqrt(128) scale
    return F.scaled_dot_product_attention(query.float(), keys.float(), values.float(), attn_mask=mask,
                                          scale=1 / math.sqrt(keys.shape[-1])).to(query.dtype)


def decode_self_attention(query, new_keys, new_values, keys, values, write_indices):
    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic_multi_out(
            DECODE_SELF_ATTENTION_PLUGIN_NAME, (query, new_keys, new_values, keys, values, write_indices),
            {"plugin_namespace": TENSORRT_PLUGIN_NAMESPACE},
            dtypes=(query.dtype, keys.dtype, values.dtype),
            shapes=(query.shape, keys.shape, values.shape), version=ONNX_OPSET_VERSION)
    keys = update_cache(keys, new_keys, write_indices)
    values = update_cache(values, new_values, write_indices)
    return decode_attention(query, keys, values, (write_indices + 1).to(torch.int32)), keys, values


# --- 모듈 ---------------------------------------------------------------------------------------------

class LayerNorm32(torch.nn.Module):
    """FP16 입력을 FP32로 정규화해 다시 FP16으로 (가중치는 FP32 유지)."""

    def __init__(self, w, b):
        super().__init__()
        self.weight = torch.nn.Parameter(w.float(), requires_grad=False)
        self.bias = torch.nn.Parameter(b.float(), requires_grad=False)

    def forward(self, x):
        return F.layer_norm(x.float(), (x.shape[-1],), self.weight, self.bias, 1e-5).to(x.dtype)


def linear(w, b=None):
    m = torch.nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
    m.weight.data = w.clone()
    if b is not None:
        m.bias.data = b.clone()
    return m.requires_grad_(False)


def pad_heads_out(w, b, n_heads, scale=1.0):
    """projection (H*64, D) -> (H*128, D). head마다 뒤 64행을 0으로 채운다."""
    d = w.shape[1]
    hd = w.shape[0] // n_heads
    wp = torch.zeros(n_heads, PLUGIN_HEAD_DIM, d, dtype=torch.float32)
    wp[:, :hd] = w.float().view(n_heads, hd, d) * scale
    bp = None
    if b is not None:
        bp = torch.zeros(n_heads, PLUGIN_HEAD_DIM, dtype=torch.float32)
        bp[:, :hd] = b.float().view(n_heads, hd) * scale
        bp = bp.reshape(-1)
    return wp.reshape(-1, d), bp


def pad_heads_in(w, n_heads):
    """out_proj (D, H*64) -> (D, H*128). head마다 뒤 64열을 0으로."""
    d = w.shape[0]
    hd = w.shape[1] // n_heads
    wp = torch.zeros(d, n_heads, PLUGIN_HEAD_DIM, dtype=torch.float32)
    wp[:, :, :hd] = w.float().view(d, n_heads, hd)
    return wp.reshape(d, -1)


class EncoderLayer(torch.nn.Module):
    def __init__(self, sd, p, n_heads):
        super().__init__()
        self.h = n_heads
        self.ln1 = LayerNorm32(sd[p + "self_attn_layer_norm.weight"], sd[p + "self_attn_layer_norm.bias"])
        a = p + "self_attn."
        self.q = linear(sd[a + "q_proj.weight"], sd[a + "q_proj.bias"])
        self.k = linear(sd[a + "k_proj.weight"])
        self.v = linear(sd[a + "v_proj.weight"], sd[a + "v_proj.bias"])
        self.o = linear(sd[a + "out_proj.weight"], sd[a + "out_proj.bias"])
        self.ln2 = LayerNorm32(sd[p + "final_layer_norm.weight"], sd[p + "final_layer_norm.bias"])
        self.fc1 = linear(sd[p + "fc1.weight"], sd[p + "fc1.bias"])
        self.fc2 = linear(sd[p + "fc2.weight"], sd[p + "fc2.bias"])

    def forward(self, x):
        b, t, d = x.shape
        h = self.ln1(x)
        q, k, v = (m(h).view(b, t, self.h, -1).transpose(1, 2) for m in (self.q, self.k, self.v))
        x = x + self.o(sdpa(q, k, v).transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class WhisperEncoder(torch.nn.Module):
    def __init__(self, sd, cfg):
        super().__init__()
        p = "model.encoder."
        self.conv1 = torch.nn.Conv1d(cfg["num_mel_bins"], cfg["d_model"], 3, padding=1)
        self.conv2 = torch.nn.Conv1d(cfg["d_model"], cfg["d_model"], 3, stride=2, padding=1)
        for name in ("conv1", "conv2"):
            getattr(self, name).weight.data = sd[f"{p}{name}.weight"].clone()
            getattr(self, name).bias.data = sd[f"{p}{name}.bias"].clone()
        self.register_buffer("pos", sd[p + "embed_positions.weight"].clone())
        self.layers = torch.nn.ModuleList(
            EncoderLayer(sd, f"{p}layers.{i}.", cfg["encoder_attention_heads"]) for i in range(cfg["encoder_layers"]))
        self.ln = LayerNorm32(sd[p + "layer_norm.weight"], sd[p + "layer_norm.bias"])

    def forward(self, input_features):
        x = input_features.to(self.conv1.weight.dtype)
        x = F.gelu(self.conv2(F.gelu(self.conv1(x)))).transpose(1, 2)
        x = x + self.pos[: x.shape[1]]
        for layer in self.layers:
            x = layer(x)
        return self.ln(x)


class CrossKeyValues(torch.nn.Module):
    def __init__(self, sd, cfg):
        super().__init__()
        self.h = cfg["decoder_attention_heads"]
        self.k, self.v = torch.nn.ModuleList(), torch.nn.ModuleList()
        for i in range(cfg["decoder_layers"]):
            a = f"model.decoder.layers.{i}.encoder_attn."
            self.k.append(linear(*pad_heads_out(sd[a + "k_proj.weight"], None, self.h)))
            self.v.append(linear(*pad_heads_out(sd[a + "v_proj.weight"], sd[a + "v_proj.bias"], self.h)))

    def forward(self, encoder_output):
        b, t, _ = encoder_output.shape
        out = []
        for k, v in zip(self.k, self.v):
            out += [k(encoder_output).view(b, t, self.h, -1).transpose(1, 2),
                    v(encoder_output).view(b, t, self.h, -1).transpose(1, 2)]
        return tuple(out)


class DecoderLayer(torch.nn.Module):
    def __init__(self, sd, p, n_heads):
        super().__init__()
        self.h = n_heads
        hd = sd[p + "self_attn.q_proj.weight"].shape[0] // n_heads
        qscale = math.sqrt(PLUGIN_HEAD_DIM / hd)  # 플러그인 1/sqrt(128) -> Whisper 1/sqrt(64)
        a, c = p + "self_attn.", p + "encoder_attn."
        self.ln1 = LayerNorm32(sd[p + "self_attn_layer_norm.weight"], sd[p + "self_attn_layer_norm.bias"])
        self.q = linear(*pad_heads_out(sd[a + "q_proj.weight"], sd[a + "q_proj.bias"], n_heads, qscale))
        self.k = linear(*pad_heads_out(sd[a + "k_proj.weight"], None, n_heads))
        self.v = linear(*pad_heads_out(sd[a + "v_proj.weight"], sd[a + "v_proj.bias"], n_heads))
        self.o = linear(pad_heads_in(sd[a + "out_proj.weight"], n_heads), sd[a + "out_proj.bias"])
        self.ln2 = LayerNorm32(sd[p + "encoder_attn_layer_norm.weight"], sd[p + "encoder_attn_layer_norm.bias"])
        self.cq = linear(*pad_heads_out(sd[c + "q_proj.weight"], sd[c + "q_proj.bias"], n_heads, qscale))
        self.co = linear(pad_heads_in(sd[c + "out_proj.weight"], n_heads), sd[c + "out_proj.bias"])
        self.ln3 = LayerNorm32(sd[p + "final_layer_norm.weight"], sd[p + "final_layer_norm.bias"])
        self.fc1 = linear(sd[p + "fc1.weight"], sd[p + "fc1.bias"])
        self.fc2 = linear(sd[p + "fc2.weight"], sd[p + "fc2.bias"])

    def forward(self, x, write_indices, self_keys, self_values, cross_keys, cross_values, cross_lengths):
        b, s, _ = x.shape
        h = self.ln1(x)
        q, k, v = (m(h).view(b, s, self.h, -1).transpose(1, 2) for m in (self.q, self.k, self.v))
        y, self_keys, self_values = decode_self_attention(q, k, v, self_keys, self_values, write_indices)
        x = x + self.o(y.transpose(1, 2).reshape(b, s, -1))
        q = self.cq(self.ln2(x)).view(b, s, self.h, -1).transpose(1, 2)
        y = decode_attention(q, cross_keys, cross_values, cross_lengths)
        x = x + self.co(y.transpose(1, 2).reshape(b, s, -1))
        return x + self.fc2(F.gelu(self.fc1(self.ln3(x)))), self_keys, self_values


class DecoderStep(torch.nn.Module):
    """input_ids (1, B) int32, write_indices (B,) int64 -> logits (B, vocab) + 갱신된 self cache."""

    def __init__(self, sd, cfg):
        super().__init__()
        p = "model.decoder."
        self.embed = torch.nn.Embedding.from_pretrained(sd[p + "embed_tokens.weight"].clone())
        self.register_buffer("pos", sd[p + "embed_positions.weight"].clone())
        self.layers = torch.nn.ModuleList(
            DecoderLayer(sd, f"{p}layers.{i}.", cfg["decoder_attention_heads"]) for i in range(cfg["decoder_layers"]))
        self.ln = LayerNorm32(sd[p + "layer_norm.weight"], sd[p + "layer_norm.bias"])

    def forward(self, input_ids, write_indices, encoder_lengths, self_cache, cross_cache):
        x = self.embed(input_ids).transpose(0, 1) + self.pos[write_indices][:, None]
        updated = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, write_indices, *self_cache[2 * i : 2 * i + 2], *cross_cache[2 * i : 2 * i + 2],
                            encoder_lengths)
            updated += [k, v]
        logits = F.linear(self.ln(x[:, -1]), self.embed.weight)
        return logits, *updated


def to_half(module):
    """LayerNorm32를 뺀 모든 가중치를 FP16으로."""
    module.half()
    for m in module.modules():
        if isinstance(m, LayerNorm32):
            m.float()
    return module


def load_hf():
    snap = sorted(glob.glob(os.path.expanduser(
        f"~/.cache/huggingface/hub/models--{VARIANT.replace('/', '--')}/snapshots/*/")))
    if not snap:
        from huggingface_hub import snapshot_download

        snap = [snapshot_download(VARIANT, allow_patterns=["*.json", "model.safetensors", "*.txt"])]
    d = Path(snap[-1])
    with open(d / "config.json") as f:
        cfg = json.load(f)
    return load_file(str(d / "model.safetensors")), cfg, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=HERE / "models" / f"whisper-{TAG}-fp16")
    ap.add_argument("--optimization-level", type=int, default=5)
    args = ap.parse_args()

    sd, cfg, src = load_hf()
    n_layers, heads = cfg["decoder_layers"], cfg["decoder_attention_heads"]
    dim = cfg["d_model"]
    dtype = torch.float16
    out = args.output_dir
    onnx_dir = out / "onnx"
    if out.exists():
        shutil.rmtree(out)
    onnx_dir.mkdir(parents=True)

    encoder = to_half(WhisperEncoder(sd, cfg)).eval()
    cross_kv = to_half(CrossKeyValues(sd, cfg)).eval()
    step = to_half(DecoderStep(sd, cfg)).eval()
    del sd

    self_names, cross_names = kv_names("self", n_layers), kv_names("cross", n_layers)
    dyn = torch.export.Dim.DYNAMIC
    with torch.inference_mode():
        torch.onnx.export(encoder, (torch.zeros(1, cfg["num_mel_bins"], 2 * N_FRAMES),), onnx_dir / "encoder.onnx",
                          input_names=("input_features",), output_names=("encoder_output",),
                          opset_version=ONNX_OPSET_VERSION)
        torch.onnx.export(cross_kv, (torch.zeros(1, N_FRAMES, dim, dtype=dtype),), onnx_dir / "cross_kv.onnx",
                          dynamic_shapes={"encoder_output": {0: dyn, 1: dyn}},
                          input_names=("encoder_output",), output_names=tuple(cross_names),
                          opset_version=ONNX_OPSET_VERSION)
        self_cache = tuple(torch.zeros(1, heads, MAX_POSITIONS, PLUGIN_HEAD_DIM, dtype=dtype) for _ in self_names)
        cross_cache = tuple(torch.zeros(1, heads, N_FRAMES, PLUGIN_HEAD_DIM, dtype=dtype) for _ in cross_names)
        torch.onnx.export(
            step,
            (torch.zeros(1, 1, dtype=torch.int32), torch.zeros(1, dtype=torch.int64),
             torch.full((1,), N_FRAMES, dtype=torch.int32), self_cache, cross_cache),
            onnx_dir / "decoder.onnx",
            dynamic_shapes={"input_ids": {1: dyn}, "write_indices": {0: dyn}, "encoder_lengths": {0: dyn},
                            "self_cache": tuple({0: dyn} for _ in self_names),
                            "cross_cache": tuple({0: dyn, 2: dyn} for _ in cross_names)},
            input_names=("input_ids", "write_indices", "encoder_lengths", *self_names, *cross_names),
            output_names=("logits", *(f"updated_{n}" for n in self_names)),
            opset_version=ONNX_OPSET_VERSION)

    # batch 1 (기존 표와 같은 조건)
    build_tensorrt_engine(onnx_dir / "encoder.onnx", out / "encoder.engine", {}, args.optimization_level,
                          strongly_typed=True)
    build_tensorrt_engine(onnx_dir / "cross_kv.onnx", out / "cross_kv.engine",
                          {"encoder_output": ((1, 1, dim), (1, N_FRAMES, dim), (1, N_FRAMES, dim))},
                          args.optimization_level, strongly_typed=True)
    cache = (heads, MAX_POSITIONS, PLUGIN_HEAD_DIM)
    prof = {"input_ids": ((1, 1),) * 3, "write_indices": ((1,),) * 3, "encoder_lengths": ((1,),) * 3}
    prof.update({n: ((1, *cache),) * 3 for n in self_names})
    prof.update({n: ((1, heads, 1, PLUGIN_HEAD_DIM), (1, heads, N_FRAMES, PLUGIN_HEAD_DIM),
                     (1, heads, N_FRAMES, PLUGIN_HEAD_DIM)) for n in cross_names})
    # export_cohere.py와 같이 decoder step은 optimization level 3 이하
    build_tensorrt_engine(onnx_dir / "decoder.onnx", out / f"decoder_{MAX_POSITIONS}.engine", prof,
                          min(args.optimization_level, 3), strongly_typed=True)

    shutil.copy(src / "tokenizer.json", out / "tokenizer.json")
    with open(out / "config.json", "w") as f:
        json.dump({"variant": VARIANT, "n_layers": n_layers, "n_heads": heads, "head_dim": PLUGIN_HEAD_DIM,
                   "max_positions": MAX_POSITIONS, "eos_id": cfg["eos_token_id"], "cache_capacity": MAX_POSITIONS,
                   "optimization_level": args.optimization_level}, f, indent=2)
    shutil.rmtree(onnx_dir)
    print("saved", out)


if __name__ == "__main__":
    main()
