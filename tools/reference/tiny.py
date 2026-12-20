"""Recompute and verify the tiny-model checkpoint files, or write them with --write."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import fp32
import fp64

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "fixtures" / "golden"
sys.path.insert(0, str(ROOT / "tests" / "fixtures" / "tiny"))
import generate as fixtures


BLOCK_WIDTHS = {
    "attn_norm": 32, "q": 32, "k": 16, "v": 16, "q_rot": 32, "k_rot": 16,
    "k_store": 16, "v_store": 16, "attention": 32, "o": 32, "residual": 32,
    "ffn_norm": 32, "gate": 48, "up": 48, "gated": 48, "down": 32, "output": 32,
}
WIDTHS = {
    "embedding": 32,
    **{f"b{i}.{k}": n for i in range(2) for k, n in BLOCK_WIDTHS.items()},
    "final_norm": 32,
    "logits": 64,
}


def close(actual, expected, label):
    for i, (x, ref) in enumerate(zip(actual, expected, strict=True)):
        if not math.isfinite(x) or abs(x - ref) > 1e-5 + 1e-4 * abs(ref):
            raise ValueError(f"{label}[{i}] got {x}, expected {ref}")


def check_operators(oracle):
    close(oracle.rms([3, 4, 0, 0], [1] * 4), [1.1999999, 1.5999999, 0, 0], "rms")
    row = [1, 2, 3, 4]
    rotated = fp64.rotate(row, 1) if oracle is fp64 else fp32.rotate(row, 1, width=4)
    close(rotated, [-1.984111, 1.995999, 2.462378, 4.001998], "rotation")
    scores, vectors = [math.log(3), 0], [[2, 6], [10, -2]]
    close(oracle.weighted_values(scores, vectors), [4, 4], "both keys")
    close(oracle.weighted_values(scores[:1], vectors[:1]), [2, 6], "first key")
    q, k, v, expected = fixtures.grouping_case((4, 2, 8))
    if oracle is fp64:
        result = fp64.attention([q], [k], [v])[0]
    else:
        result = fp32.attend(q, [{"k_store": k, "v_store": v}], wrong_group=False)
    close(result, expected, "grouped attention")


def check_identity(case, output):
    for name in ("embedding", "b0.output", "b1.output"):
        close(output[name][0], [1.0] * 32, name)
    unit = 1 / math.sqrt(1.000001)
    close(output["final_norm"][0], [unit] * 32, "final_norm")
    expected = [0.0] * 64
    expected[3], expected[5] = 32 * unit, 64 * unit
    if case in ("tie", "masked"):
        expected[4] = expected[5]
    if case == "masked":
        expected[63] = 96 * unit
    logits = output["logits"][0]
    close(logits, expected, "raw logits")
    if case != "identity" and logits[4] != logits[5]:
        raise ValueError(f"Missing exact tie for {case}")
    valid = [i for i in range(64) if i not in fixtures.INVALID_IDS[case]]
    if max(valid, key=logits.__getitem__) != (5 if case == "identity" else 4):
        raise ValueError(f"Wrong winner for {case}")


def rounding_cases():
    # Signed zero, subnormal boundary, normal boundary, ties near one, largest finite.
    bits = [
        (0x00000000, 0x0000), (0x80000000, 0x8000),
        (0x33000000, 0x0000), (0x33000001, 0x0001), (0x33800000, 0x0001),
        (0x387FC000, 0x03FF), (0x38800000, 0x0400),
        (0x3F800FFF, 0x3C00), (0x3F801000, 0x3C00), (0x3F801001, 0x3C01),
        (0x3F803000, 0x3C02), (0xBF801000, 0xBC00), (0x477FE000, 0x7BFF),
    ]
    for source, expected in bits:
        value = struct.unpack("<f", struct.pack("<I", source))[0]
        if struct.pack("<e", fp32.stored(value)) != struct.pack("<H", expected):
            raise ValueError(f"Failed binary16 conversion of {source:08x}")
    return "".join(f"{x:08x} {y:04x}\n" for x, y in bits).encode("ascii")


def serialize(output, rows):
    if list(output) != list(WIDTHS):
        raise ValueError("Unexpected checkpoint names or order")
    lines = []
    for name, width in WIDTHS.items():
        matrix = output[name]
        if len(matrix) != rows or any(len(row) != width for row in matrix):
            raise ValueError(f"Wrong checkpoint shape for {name}")
        values = [x for row in matrix for x in row]
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Nonfinite value in {name}")
        lines.append(f"{name} {len(values)} " + " ".join(format(x, ".17g") for x in values))
    return ("\n".join(lines) + "\n").encode("ascii")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def regenerate():
    files = {"rounding.txt": rounding_cases()}
    for oracle in (fp64, fp32):
        check_operators(oracle)
        for case in ("identity", "tie", "masked", "asymmetric"):
            tokens = fixtures.PREFIX[case]
            output = oracle.forward(fixtures.load(case), tokens)
            if case != "asymmetric":
                check_identity(case, output)
            files[f"{case}.{oracle.__name__}.txt"] = serialize(output, len(tokens))
    sources = [Path(path).resolve() for path in (__file__, fp64.__file__, fp32.__file__, fixtures.__file__)]
    manifest = {
        "sources_sha256_lf": {
            p.relative_to(ROOT).as_posix(): sha256(p.read_text(encoding="utf-8").encode("utf-8"))
            for p in sources
        },
        "weights_sha256": fixtures.DIGESTS,
        "prefixes": fixtures.PREFIX,
        "invalid_ids": fixtures.INVALID_IDS,
        "outputs_sha256": {name: sha256(content) for name, content in files.items()},
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace golden outputs and manifest")
    args = parser.parse_args()
    files = regenerate()
    if args.write:
        GOLDEN.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = GOLDEN / name
        if args.write:
            path.write_bytes(content)
        if path.read_bytes() != content:
            raise ValueError(f"Regenerated bytes differ for {path}")
    print("Verified hand checks, 13 rounding cases and 8 traces of 37 checkpoints")
    print("manifest.json SHA-256", sha256(files["manifest.json"]))


if __name__ == "__main__":
    main()
