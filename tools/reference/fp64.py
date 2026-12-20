"""Direct tiny-model equations in double precision, with no storage rounding."""

from math import cos, exp, fsum, sin, sqrt


def rms(row, gains):
    rms_value = sqrt(fsum(x * x for x in row) / len(row) + 1e-6)
    return [x * g / rms_value for x, g in zip(row, gains, strict=True)]


def rotate(head, position):
    half = len(head) // 2
    angles = [position / (1_000_000 ** (i / half)) for i in range(half)]
    crossed = [-x for x in head[half:]] + head[:half]
    return [
        x * cos(theta) + y * sin(theta)
        for x, y, theta in zip(head, crossed, angles * 2, strict=True)
    ]


def weighted_values(scores, vectors):
    # The caller supplies only the visible keys.
    maximum = max(scores)
    weights = [exp(x - maximum) for x in scores]
    total = fsum(weights)
    return [
        fsum(x * w for x, w in zip(column, weights, strict=True)) / total
        for column in zip(*vectors, strict=True)
    ]


def linear(rows, matrix, bias=None):
    width = len(rows[0])
    columns = [matrix[i : i + width] for i in range(0, len(matrix), width)]
    offsets = [0] * len(columns) if bias is None else bias
    return [
        [
            fsum(x * y for x, y in zip(row, column, strict=True)) + b
            for column, b in zip(columns, offsets, strict=True)
        ]
        for row in rows
    ]


def heads(row):
    return [row[i : i + 8] for i in range(0, len(row), 8)]


def rotated(rows):
    return [
        [x for head in heads(row) for x in rotate(head, position)]
        for position, row in enumerate(rows)
    ]


def attention(queries, keys, values):
    result = []
    for pos, row in enumerate(queries):
        attended = []
        for query, kv in zip(heads(row), (0, 0, 1, 1), strict=True):
            scores = [
                fsum(q * k for q, k in zip(query, heads(key)[kv], strict=True)) / sqrt(8)
                for key in keys[: pos + 1]
            ]
            attended.extend(weighted_values(scores, [heads(v)[kv] for v in values[: pos + 1]]))
        result.append(attended)
    return result


def add(left, right):
    return [
        [x + y for x, y in zip(a, b, strict=True)]
        for a, b in zip(left, right, strict=True)
    ]


def forward(weights, tokens):
    table = weights["embedding"]
    rows = [list(table[t * 32 : (t + 1) * 32]) for t in tokens]
    checkpoints = {"embedding": rows}
    for i in range(2):
        block = f"block.{i}."
        tensors = {k.removeprefix(block): v for k, v in weights.items() if k.startswith(block)}
        step = {"attn_norm": [rms(row, tensors["attn_norm"]) for row in rows]}
        for key in ("q", "k", "v"):
            step[key] = linear(step["attn_norm"], tensors[key], tensors[key + "_bias"])
        step["q_rot"] = rotated(step["q"])
        step["k_rot"] = rotated(step["k"])
        step["k_store"] = step["k_rot"]
        step["v_store"] = step["v"]
        step["attention"] = attention(step["q_rot"], step["k_store"], step["v_store"])
        step["o"] = linear(step["attention"], tensors["o"])
        step["residual"] = add(rows, step["o"])
        step["ffn_norm"] = [rms(row, tensors["ffn_norm"]) for row in step["residual"]]
        step["gate"] = linear(step["ffn_norm"], tensors["gate"])
        step["up"] = linear(step["ffn_norm"], tensors["up"])
        step["gated"] = [
            [g * u / (1 + exp(-g)) for g, u in zip(gate, up, strict=True)]
            for gate, up in zip(step["gate"], step["up"], strict=True)
        ]
        step["down"] = linear(step["gated"], tensors["down"])
        rows = step["output"] = add(step["residual"], step["down"])
        checkpoints.update({f"b{i}.{name}": data for name, data in step.items()})
    checkpoints["final_norm"] = [rms(row, weights["final_norm"]) for row in rows]
    checkpoints["logits"] = linear(checkpoints["final_norm"], table)
    return checkpoints
