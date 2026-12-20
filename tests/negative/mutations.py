"""Task 016. Compare each changed computation to the immutable, clean trace."""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "reference"))
from tiny import GOLDEN, fixtures, fp32

EXPECTED = {"bias": "b0.q", "rotation": "b0.q_rot",
            "future": "b0.attention", "group": "b0.attention"}


def first_error(output):
    lines = (GOLDEN / "asymmetric.fp32.txt").read_text(encoding="ascii").splitlines()
    for line, (checkpoint, rows) in zip(lines, output.items(), strict=True):
        label, count, *values = line.split()
        if label != checkpoint or len(values) != int(count):
            raise ValueError(f"Malformed trace at {checkpoint}")
        got = (x for row in rows for x in row)
        for i, (x, y) in enumerate(zip(got, map(float, values), strict=True)):
            if not math.isfinite(x) or abs(x - y) > 1e-5 + 1e-4 * abs(y):
                return label, i // len(rows[0]), i % len(rows[0]), x, y
    return None


def main():
    weights = fixtures.load("asymmetric")
    tokens = fixtures.PREFIX["asymmetric"]
    for mutation in [None, *EXPECTED, None]:
        failure = first_error(fp32.forward(weights, tokens, mutation=mutation))
        if (failure[0] if failure else None) != EXPECTED.get(mutation):
            raise RuntimeError(f"{mutation}: unexpected first difference {failure}")
        print(mutation or "unchanged", failure or "PASS")


if __name__ == "__main__":
    main()
