"""Verify identity and shapes before and after native reads of the reference arrays."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/reference/qwen"))
from anchors import Anchors


def check(binary):
    reference = Anchors()
    reference.check_all()
    lines = []
    for name in ("raw", "uneven", "chat"):
        ids = reference.cases[name]["ids"]
        lines.append(" ".join(map(str, [len(ids), *ids])))
    result = subprocess.run([binary], cwd=ROOT, input="\n".join(lines) + "\n",
                            text=True, stdout=subprocess.PIPE)
    print(result.stdout, end="")
    result.check_returncode()
    # The independent oracle ranks before the native sampler runs. This catches
    # a mask or tie-breaking regression shared by both native comparisons.
    rows = re.findall(r"^expected=(\d+) second=(\d+) margin=(\S+) chosen=(\d+)",
                      result.stdout, re.MULTILINE)
    order = ("raw/logits", "uneven/logits.p8", "uneven/logits", "chat/logits")
    for label, (top, second, margin, chosen) in zip(order, rows, strict=True):
        pinned = reference.manifest["storage_drift"][label + ".f32"]["stored"]
        if (int(top) != pinned["top"] or int(second) != pinned["second"]
                or abs(float(margin) - pinned["margin"]) > 1e-8
                or (pinned["margin"] > 0.10 and int(chosen) != pinned["top"])):
            raise ValueError(f"independent ranking mismatch for {label}")
    print("PASS independent top two and margin checks")
    print("PASS reverified", reference.check_all(), "stored-precision arrays")


if __name__ == "__main__":
    check(sys.argv[1])
