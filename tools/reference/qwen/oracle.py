"""Independent Qwen2.5-0.5B equations for fixed teacher-forced prefixes."""

import hashlib
import json
import math
import struct

import numpy as np


CHECKPOINT = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
VOCAB = 151936
WIDTH = 896
LAYERS = 24
HEAD = 64


def half(x):
    return x.astype("<f2").astype("<f4")


class Source:
    """Read one tensor or a contiguous range of its rows at a time."""

    def __init__(self, stream, stored):
        self.stream = stream
        self.stored = stored
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT:
            raise ValueError("wrong checkpoint")
        stream.seek(0)
        size, = struct.unpack("<Q", stream.read(8))
        if size > 1 << 20:
            raise ValueError("oversized header")
        self.info = json.loads(stream.read(size))
        self.base = 8 + size
        self.used = set()

    def read(self, name, start=0, stop=None):
        info = self.info["model." + name]
        self.used.add(name)
        rows, *tail = info["shape"]
        stride = 2 * math.prod(tail)
        left, right = info["data_offsets"]
        stop = rows if stop is None else stop
        if (info["dtype"] != "BF16" or right - left != rows * stride
                or not 0 <= start < stop <= rows):
            raise ValueError(f"invalid tensor {name}")
        self.stream.seek(self.base + left + start * stride)
        words = np.frombuffer(self.stream.read((stop - start) * stride), dtype="<u2")
        data = words.astype("<u4")
        data <<= 16
        x = data.view("<f4").reshape(stop - start, *tail)
        return half(x) if self.stored else x


def linear(x, weights):
    # Vectorize independent rows and outputs only. Sum products left to right
    # across channels, with separate FP32 rounding at multiplication and addition.
    result = np.zeros((len(x), len(weights)), dtype=np.float32)
    product = np.empty_like(result)
    for a, b in zip(x.T.copy(), weights.T.copy(), strict=True):
        np.multiply(a[:, None], b, out=product)
        np.add(result, product, out=result)
    return result


def total(x):
    return np.cumsum(x, axis=-1, dtype=np.float32)[..., -1:]


def rms(x, gain):
    mean = total(x * x) / np.float32(WIDTH)
    inverse = np.float32(1) / np.sqrt(mean + np.float32(1e-6))
    return (x * inverse) * gain


def rotation(positions):
    frequencies = np.array([1_000_000 ** (-2 * i / HEAD) for i in range(HEAD // 2)], "<f4")
    angles = np.asarray(positions, "<f4")[:, None, None] * frequencies
    cos = np.cos(angles.astype("<f8")).astype("<f4")
    sin = np.sin(angles.astype("<f8")).astype("<f4")

    def apply(x):
        heads = x.reshape(len(x), -1, HEAD)
        a, b = np.split(heads, 2, axis=2)
        return np.concatenate((a * cos - b * sin, b * cos + a * sin), axis=2).reshape(x.shape)

    return apply


def attention(q, k, v, positions):
    # A contiguous group of seven query heads shares one KV head. The start
    # of the current prefix is row - position, even for a batch of prompts.
    queries = q.reshape(-1, 2, 7, HEAD)
    keys = k.reshape(-1, 2, HEAD)
    values = v.reshape(-1, 2, HEAD)
    result = np.empty_like(queries)
    for row, position in enumerate(positions):
        visible = slice(row - position, row + 1)
        dots = total(queries[row] * keys[visible, :, None, :])[..., 0]
        scores = dots.transpose(1, 2, 0) / np.float32(8)
        exp = np.exp((scores - scores.max(axis=-1, keepdims=True)).astype("<f8")).astype("<f4")
        probabilities = exp / total(exp)
        products = probabilities[:, :, None, :] * values[visible].transpose(1, 2, 0)[:, None]
        result[row] = total(products)[..., 0]
    return result.reshape(q.shape)


def block(source, layer, x, rotate, positions):
    def get(name):
        return source.read(f"layers.{layer}.{name}")

    t = {"attn_norm": rms(x, get("input_layernorm.weight"))}
    for channel in "qkv":
        name = f"self_attn.{channel}_proj"
        t[channel] = linear(t["attn_norm"], get(name + ".weight")) + get(name + ".bias")
    t["q_rot"] = rotate(t["q"])
    t["k_rot"] = rotate(t["k"])
    t["k_store"] = half(t["k_rot"]) if source.stored else t["k_rot"]
    t["v_store"] = half(t["v"]) if source.stored else t["v"]
    t["attention"] = attention(t["q_rot"], t["k_store"], t["v_store"], positions)
    t["o"] = linear(t["attention"], get("self_attn.o_proj.weight"))
    t["residual"] = x + t["o"]
    t["ffn_norm"] = rms(t["residual"], get("post_attention_layernorm.weight"))
    for channel in ("gate", "up"):
        t[channel] = linear(t["ffn_norm"], get(f"mlp.{channel}_proj.weight"))
    gate = t["gate"]
    silu = gate / (np.float32(1) + np.exp(-gate.astype("<f8")).astype("<f4"))
    t["gated"] = silu * t["up"]
    t["down"] = linear(t["gated"], get("mlp.down_proj.weight"))
    t["output"] = t["residual"] + t["down"]
    return t


def forward(source, prefixes, save, selected):
    """Call save(name, rows) with full teacher-forced checkpoints, return selected logits."""
    ids = [i for prefix in prefixes for i in prefix]
    positions = [i for prefix in prefixes for i in range(len(prefix))]
    if any(i < 0 or i >= 151665 for i in ids) or not all(prefixes):
        raise ValueError("bad teacher-forced IDs")
    rotate = rotation(positions)
    table = "embed_tokens.weight"
    x = np.concatenate([source.read(table, i, i + 1) for i in ids])
    save("embedding", x)
    for layer in range(LAYERS):
        traces = block(source, layer, x, rotate, positions)
        for name, rows in traces.items():
            if rows.dtype != np.float32 or not np.isfinite(rows).all():
                raise ArithmeticError(f"invalid FP32 result at layer {layer} {name}")
            if layer in (0, 12, 23):
                save(f"b{layer}.{name}", rows)
        x = traces["output"]
    normalized = rms(x, source.read("norm.weight"))
    save("final_norm", normalized)
    if len(source.used) != 290:
        raise ValueError("expected exactly 290 tensors")
    logits = np.empty((len(selected), VOCAB), dtype=np.float32)
    for start in range(0, VOCAB, 4096):
        end = min(start + 4096, VOCAB)
        logits[:, start:end] = linear(normalized[selected], source.read(table, start, end))
    if not np.isfinite(logits).all():
        raise ArithmeticError("nonfinite logits")
    return logits
