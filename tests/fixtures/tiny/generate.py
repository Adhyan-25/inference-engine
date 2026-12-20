"""Reproduce and check the tiny FP32 fixtures with the Python standard library."""

import argparse
import hashlib
import math
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parent
STOP_IDS = (62, 63)
EPSILON = 1e-6
PREFIX = {
    "asymmetric": (3, 17, 5, 29, 17, 61),
    "identity": (3,),
    "tie": (3,),
    "masked": (3,),
}
INVALID_IDS = {case: (63,) if case == "masked" else () for case in PREFIX}
BLOCK = {
    "attn_norm": (32,),
    "q": (32, 32),
    "q_bias": (32,),
    "k": (16, 32),
    "k_bias": (16,),
    "v": (16, 32),
    "v_bias": (16,),
    "o": (32, 32),
    "ffn_norm": (32,),
    "gate": (48, 32),
    "up": (48, 32),
    "down": (32, 48),
}
SHAPES = {
    "embedding": (64, 32),
    **{f"block.{i}.{name}": shape for i in range(2) for name, shape in BLOCK.items()},
    "final_norm": (32,),
}
DIGESTS = {
    "asymmetric": "59e3d7ca69c8db5955664a1f4ffeb6558f7727ec0646ec2929609dcd638aade6",
    "identity": "7796795a36d563e57acb065cd239e5e5b91b3c7b3fc9a574618583844a287fef",
}

# Single visible key. Each entry gives the expected value head for a query head.
GROUPING = {
    (4, 2, 8): (0, 0, 1, 1),
    (14, 2, 64): (0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1),
}


def generate(case):
    if case not in DIGESTS:
        raise ValueError(f"No base file for {case!r}")
    data = bytearray()
    bias_index = 0
    for name, shape in SHAPES.items():
        n = math.prod(shape)
        norm = name.endswith("_norm")
        if case == "identity":
            values = [float(norm)] * n
            if name == "embedding":
                values[3 * 32 : 4 * 32] = [1.0] * 32
                values[5 * 32 : 6 * 32] = [2.0] * 32
        elif name.endswith("_bias"):
            # Permute 128 distinct odd numerators across both blocks.
            values = [
                (2 * ((53 * i + 91) % 128) - 127) / 1024
                for i in range(bias_index, bias_index + n)
            ]
            bias_index += n
        else:
            stream = hashlib.shake_256(f"tiny-v1/{name}".encode("ascii")).digest(n)
            scale = 1024 if norm or name == "embedding" else 2048
            values = [float(norm) + (2 * b - 255) / scale for b in stream]
        data.extend(struct.pack(f"<{n}f", *values))
    return bytes(data)


def check_digest(case, data):
    if len(data) != 70784 or hashlib.sha256(data).hexdigest() != DIGESTS[case]:
        raise ValueError(f"Unexpected length or SHA-256 for {case}.bin")


def load(case):
    """Return verified weights as flat row-major tuples, including any tie edits."""
    if case not in PREFIX:
        raise ValueError(f"Unknown fixture {case!r}")
    base = "identity" if case in ("tie", "masked") else case
    data = (ROOT / f"{base}.bin").read_bytes()
    check_digest(base, data)
    weights = {}
    offset = 0
    for name, shape in SHAPES.items():
        n = math.prod(shape)
        weights[name] = struct.unpack_from(f"<{n}f", data, offset)
        offset += n * 4
    if case in ("tie", "masked"):
        rows = list(weights["embedding"])
        rows[4 * 32 : 5 * 32] = rows[5 * 32 : 6 * 32]
        if case == "masked":
            rows[63 * 32 :] = [3.0] * 32
        weights["embedding"] = tuple(rows)
    return weights


def grouping_case(shape):
    """Flat Q, K, V and expected attention output at position zero."""
    queries, kv, width = shape
    q = (0.0,) * (queries * width)
    k = (0.0,) * (kv * width)
    positive = tuple(1 + i / 128 for i in range(width))
    rows = (positive, tuple(-x for x in positive))
    expected = tuple(x for h in GROUPING[shape] for x in rows[h])
    return q, k, rows[0] + rows[1], expected


def check_grouping():
    for shape in GROUPING:
        queries, kv, width = shape
        _, _, values, expected = grouping_case(shape)
        ratio = queries // kv
        wrong = 7 if ratio == 2 else 2
        for divisor in (ratio, wrong):
            # Slices let the wrong ratio run to completion even for nonexistent heads.
            output = tuple(
                x for h in range(queries)
                for x in values[h // divisor * width : (h // divisor + 1) * width]
            )
            if (output == expected) != (divisor == ratio):
                raise ValueError(f"Grouping control failed for {queries} heads, divisor {divisor}")
        print(f"Grouping {queries}/{kv} x {width} accepts {ratio} and rejects {wrong}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="restore both pinned files")
    args = parser.parse_args()
    for case, digest in DIGESTS.items():
        data = generate(case)
        check_digest(case, data)
        path = ROOT / f"{case}.bin"
        if args.write:
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError(f"Fixture differs from its generator: {path}")
        print(f"{path.name} {len(data)} bytes SHA-256 {digest}")
    weights = load("asymmetric")
    biases = [v for name, row in weights.items() if name.endswith("_bias") for v in row]
    if len(set(biases)) != 128 or 0 in biases:
        raise ValueError("Expected 128 distinct nonzero biases")
    for values in weights.values():
        half = f"<{len(values)}e"
        if struct.unpack(half, struct.pack(half, *values)) != values:
            raise ValueError("FP16 conversion changed an asymmetric weight")
    for case, winner in (("identity", 5), ("tie", 4), ("masked", 4)):
        rows = load(case)["embedding"]
        scores = [sum(rows[i : i + 32]) for i in range(0, len(rows), 32)]
        if case != "identity" and scores[4] != scores[5]:
            raise ValueError(f"Missing tie in {case}")
        valid = [i for i in range(64) if i not in INVALID_IDS[case]]
        if max(valid, key=scores.__getitem__) != winner:
            raise ValueError(f"Wrong valid winner for {case}")
        if case == "masked" and scores[63] <= scores[winner]:
            raise ValueError("Masked row must beat every valid row before filtering")
    check_grouping()


if __name__ == "__main__":
    main()
