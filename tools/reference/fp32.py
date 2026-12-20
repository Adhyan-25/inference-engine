"""Scalar FP32 oracle. Narrow weights, rotated keys and values to binary16."""

import math
import struct


FLOAT = struct.Struct("<f")
HALF = struct.Struct("<e")


def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]


def stored(x):
    return HALF.unpack(HALF.pack(x))[0]


def dot(left, right):
    result = 0.0
    for a, b in zip(left, right, strict=True):
        result = f32(result + f32(a * b))
    return result


def project(row, weights, bias=None):
    n = len(row)
    result = []
    for start in range(0, len(weights), n):
        value = dot(row, weights[start : start + n])
        result.append(value if bias is None else f32(value + bias[start // n]))
    return result


def rms(row, gains):
    mean = f32(dot(row, row) / len(row))
    scale = f32(1.0 / f32(math.sqrt(f32(mean + f32(1e-6)))))
    return [f32(f32(x * scale) * gain) for x, gain in zip(row, gains, strict=True)]


def rotate(row, position, width=8):
    result = list(row)
    for start in range(0, len(row), width):
        for i in range(width // 2):
            angle = f32(position * f32(1_000_000 ** (-2 * i / width)))
            c, s = f32(math.cos(angle)), f32(math.sin(angle))
            a = start + i
            b = a + width // 2
            result[a] = f32(f32(row[a] * c) - f32(row[b] * s))
            result[b] = f32(f32(row[b] * c) + f32(row[a] * s))
    return result


def weighted_values(scores, vectors):
    biggest = max(scores)
    exps = [f32(math.exp(f32(x - biggest))) for x in scores]
    total = 0.0
    for x in exps:
        total = f32(total + x)
    probabilities = [f32(x / total) for x in exps]
    return [dot(probabilities, column) for column in zip(*vectors, strict=True)]


def attend(query, visible, wrong_group):
    result = []
    scale = f32(1 / math.sqrt(8))
    for h in range(4):
        offset = 8 * (h % 2 if wrong_group else h // 2)
        q = query[h * 8 : h * 8 + 8]
        scores, vectors = [], []
        for token in visible:
            key = token["k_store"][offset : offset + 8]
            scores.append(f32(dot(q, key) * scale))
            vectors.append(token["v_store"][offset : offset + 8])
        result.extend(weighted_values(scores, vectors))
    return result


def forward(weights, tokens, mutation=None):
    """Compute all rows. Optional negative controls change the first block only."""
    if mutation not in (None, "rotation", "bias", "future", "group"):
        raise ValueError(f"Unknown mutation {mutation!r}")
    weights = {key: [stored(x) for x in values] for key, values in weights.items()}
    table = weights["embedding"]
    rows = [table[t * 32 : t * 32 + 32] for t in tokens]
    checkpoints = {"embedding": rows}
    for layer in range(2):
        prefix = f"block.{layer}."
        change = mutation if layer == 0 else None
        batch = []
        for pos, row in enumerate(rows):
            normalized = rms(row, weights[prefix + "attn_norm"])
            token = {"attn_norm": normalized}
            for name in ("q", "k", "v"):
                key = prefix + name
                bias = None if change == "bias" and name == "q" else weights[key + "_bias"]
                token[name] = project(normalized, weights[key], bias)
            token["q_rot"] = rotate(token["q"], -pos if change == "rotation" else pos)
            token["k_rot"] = rotate(token["k"], pos)
            token["k_store"] = [stored(x) for x in token["k_rot"]]
            token["v_store"] = [stored(x) for x in token["v"]]
            batch.append(token)
        for pos, token in enumerate(batch):
            end = pos + (2 if change == "future" else 1)
            token["attention"] = attend(token["q_rot"], batch[:end], change == "group")
            token["o"] = project(token["attention"], weights[prefix + "o"])
            residual = [f32(x + y) for x, y in zip(rows[pos], token["o"], strict=True)]
            token["residual"] = residual
            token["ffn_norm"] = rms(residual, weights[prefix + "ffn_norm"])
            for name in ("gate", "up"):
                token[name] = project(token["ffn_norm"], weights[prefix + name])
            gated = []
            for g, u in zip(token["gate"], token["up"], strict=True):
                silu = f32(g / f32(1 + f32(math.exp(-g))))
                gated.append(f32(silu * u))
            token["gated"] = gated
            token["down"] = project(gated, weights[prefix + "down"])
            token["output"] = [f32(x + y) for x, y in zip(residual, token["down"], strict=True)]
        for key in batch[0]:
            checkpoints[f"b{layer}.{key}"] = [token[key] for token in batch]
        rows = checkpoints[f"b{layer}.output"]
    checkpoints["final_norm"] = [rms(row, weights["final_norm"]) for row in rows]
    checkpoints["logits"] = [project(row, table) for row in checkpoints["final_norm"]]
    return checkpoints
