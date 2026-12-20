"""Build local, deterministic FP32 traces and compare their identities."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import threadpoolctl

from oracle import CHECKPOINT, Source, forward


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/fixtures/qwen"
OUTPUT = ROOT / "build/qwen-references"
WEIGHTS = ROOT / "assets/weights/qwen2.5-0.5b/model.safetensors"
MANIFEST = FIXTURES / "manifest.json"
MODES = {
    "source": "BF16 widened to FP32. Rotated keys and projected values remain FP32.",
    "stored": "BF16 widened to FP32. Round all weights and biases to FP16, then widen. "
              "Also round rotated keys and projected values to FP16, then widen.",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def environment():
    versions = (platform.python_version(), np.__version__, threadpoolctl.__version__)
    if versions != ("3.13.18", "2.2.6", "3.6.0") or sys.implementation.name != "cpython":
        raise ValueError("wrong Python or package versions")
    pools = threadpoolctl.threadpool_info()
    if any(p["num_threads"] != 1 for p in pools):
        raise ValueError("multiple native threads")
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "threadpoolctl": threadpoolctl.__version__,
        "pools": [{k: p[k] for k in ("internal_api", "version", "architecture", "num_threads")}
                  for p in pools],
    }


def run(mode, cases):
    start = time.perf_counter()
    target = OUTPUT / mode
    files = {}
    prefixes = [case["ids"] for case in cases.values()]
    offsets = [0]
    selected = []
    for name, ids in zip(cases, prefixes, strict=True):
        (target / name).mkdir(parents=True, exist_ok=True)
        if name == "uneven":
            selected.append((name, 8, offsets[-1] + 8))
        offsets.append(offsets[-1] + len(ids))
        selected.append((name, len(ids) - 1, offsets[-1] - 1))

    def save(key, data):
        raw = data.astype("<f4", copy=False).tobytes()
        (target / key).write_bytes(raw)
        files[key] = {"shape": list(data.shape), "sha256": digest(raw)}

    def checkpoint(label, rows):
        for i, name in enumerate(cases):
            save(f"{name}/{label}.f32", rows[offsets[i]:offsets[i+1]])

    with WEIGHTS.open("rb") as stream:
        weights = Source(stream, stored=mode == "stored")
        logits = forward(weights, prefixes, checkpoint, [i for _, _, i in selected])
    rows = {}
    for (name, position, _), row in zip(selected, logits, strict=True):
        suffix = "" if position == len(cases[name]["ids"]) - 1 else f".p{position}"
        key = f"{name}/logits{suffix}.f32"
        save(key, row[None, :])
        rows[key] = (position, row)
    # Read back each emitted artifact before pinning the inventory.
    for key, metadata in files.items():
        if digest((target / key).read_bytes()) != metadata["sha256"]:
            raise ValueError(f"changed output {mode}/{key}")
    index = json_bytes({"mode": mode, "files": files})
    (target / "index.json").write_bytes(index)
    print(mode, len(files), "arrays", digest(index), f"{time.perf_counter()-start:.2f}s", flush=True)
    return rows, digest(index)


def ranking(row):
    valid = np.r_[0:151644, 151645]
    best, second = valid[np.argsort(-row[valid], kind="stable")[:2]]
    return {
        "top": int(best), "second": int(second),
        "margin": float(row[best]) - float(row[second]),
        "nonfinite": int(np.count_nonzero(~np.isfinite(row))),
    }


def compare(source, stored):
    drift = {}
    for name, (position, row) in source.items():
        _, matched = stored[name]
        before, after = ranking(row), ranking(matched)
        flip = before["top"] != after["top"]
        difference = np.abs(row.astype("<f8") - matched)
        drift[name] = {
            "position": position, "source": before, "stored": after,
            "max_abs": float(difference.max()), "worst_logit": int(difference.argmax()),
            "top_changed": flip,
            "review_required": flip and max(before["margin"], after["margin"]) > 0.10,
        }
        print(name, before["top"], after["top"], "max_abs", drift[name]["max_abs"],
              "stored margin", after["margin"])
    return drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="replace the tracked manifest")
    args = parser.parse_args()
    np.seterr(divide="raise", invalid="raise", over="raise")
    inputs = (FIXTURES / "inputs.json").read_bytes()
    cases = json.loads(inputs)
    identity = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "model_sha256": CHECKPOINT,
        "inputs_sha256": digest(inputs),
        "environment": environment(),
        "code_sha256": {f: digest(Path(__file__).with_name(f).read_bytes())
                        for f in ("freeze.py", "oracle.py")},
        "rounding": MODES,
        "dtype": "little-endian FP32, C row order",
        "checkpoints": [0, 12, 23],
        "valid_ids": [[0, 151643], [151645, 151645]],
    }
    if not args.freeze:
        expected = json.loads(MANIFEST.read_bytes())
        if any(expected[k] != value for k, value in identity.items()):
            raise ValueError("oracle inputs, code or environment changed")
    source, source_id = run("source", cases)
    stored, stored_id = run("stored", cases)
    drift = compare(source, stored)
    if any(record["review_required"] for record in drift.values()):
        raise ValueError("high-margin storage flip needs review")
    if not any(record["stored"]["margin"] <= 0.10 for record in drift.values()):
        raise ValueError("missing near tie")
    identity["index_sha256"] = {"source": source_id, "stored": stored_id}
    identity["storage_drift"] = drift
    data = json_bytes(identity)
    if args.freeze:
        MANIFEST.write_bytes(data)
    if MANIFEST.read_bytes() != data:
        raise ValueError("generated references differ from the frozen manifest")
    print("PASS manifest", digest(data))


if __name__ == "__main__":
    main()
