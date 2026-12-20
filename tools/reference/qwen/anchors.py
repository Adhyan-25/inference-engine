"""Verify or read frozen Qwen checkpoints using only the Python standard library."""

import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests/fixtures/qwen"
OUTPUT = ROOT / "build/qwen-references"
ANCHORS_SHA256 = "bee996a08fab454a27eaea0237d908acaf56da101ab37c5ebdc541657fdcfced"


def verified(path, sha256, limit=65536):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"changed or oversized reference: {path}")
    return data


def shapes(plan):
    """Derive widths from the checkpoint architecture independently of the array index."""
    widths = dict.fromkeys(("attn_norm", "q", "q_rot", "attention", "o", "residual",
                            "ffn_norm", "down", "output"), 896)
    widths.update(dict.fromkeys(("k", "v", "k_rot", "k_store", "v_store"), 128))
    widths.update(dict.fromkeys(("gate", "up", "gated"), 4864))
    for name, case in plan["anchors"].items():
        count = case["tokens"]
        for label in ("embedding", "final_norm"):
            yield f"{name}/{label}.f32", [count, 896]
        for layer in plan["layers"]:
            for label, width in widths.items():
                yield f"{name}/b{layer}.{label}.f32", [count, width]
        for position in case["positions"]:
            suffix = "" if position == count - 1 else f".p{position}"
            yield f"{name}/logits{suffix}.f32", [1, 151936]


class Anchors:
    def __init__(self, mode="stored", root=OUTPUT):
        if mode not in ("source", "stored"):
            raise ValueError("unsupported reference precision")
        self.mode = mode
        self.directory = Path(root) / mode
        plan = json.loads(verified(FIXTURES / "anchors.json", ANCHORS_SHA256))
        self.manifest = json.loads(verified(FIXTURES / "manifest.json", plan["manifest_sha256"]))
        self.cases = json.loads(verified(FIXTURES / "inputs.json", self.manifest["inputs_sha256"]))
        text = json.loads(verified(FIXTURES.parent / "text/qwen2.5-0.5b.json",
                                   plan["text_fixture_sha256"]))
        hello = next(case for case in text["cases"] if case["name"] == "english")
        if text["revision"] != self.manifest["revision"] or plan["layers"] != self.manifest["checkpoints"]:
            raise ValueError("wrong checkpoint identity")
        for name, mode_name in (("raw", "raw"), ("chat", "single_user")):
            case = self.cases[name]
            if (case["mode"] != mode_name or case["text"] != hello["input"]
                    or case["ids"] != hello[mode_name]["ids"]):
                raise ValueError(f"wrong {name} token trace")
        for name, anchor in plan["anchors"].items():
            case = self.cases[name]
            if len(case["ids"]) != anchor["tokens"] or case["split"] != anchor["split"]:
                raise ValueError(f"wrong length or split for {name}")
        if len(self.cases["uneven"]["ids"]) != plan["chunk_size"] + 1:
            raise ValueError("missing partial final chunk")

        index = json.loads(verified(self.directory / "index.json", self.manifest["index_sha256"][mode]))
        self.files = index["files"]
        actual = {k: file["shape"] for k, file in self.files.items()}
        if index["mode"] != mode or actual != dict(shapes(plan)):
            raise ValueError("unexpected checkpoint set or dimensions")

    def _read(self, key):
        record = self.files[key]
        size = math.prod(record["shape"]) * 4
        data = verified(self.directory / key, record["sha256"], size)
        if len(data) != size:
            raise ValueError(f"wrong byte length: {key}")
        return data

    def row(self, case, label, position):
        """Position is absolute within the named prompt, including for logits."""
        length = len(self.cases[case]["ids"])
        if not 0 <= position < length:
            raise IndexError("position outside the prompt")
        suffix = ""
        offset = position
        if label == "logits":
            suffix = "" if position == length - 1 else f".p{position}"
            offset = 0
        key = f"{case}/{label}{suffix}.f32"
        if key not in self.files or "/" in label or label.startswith("logits."):
            raise KeyError(f"no selected checkpoint for {case}, {label}, position {position}")
        data = self._read(key)
        stride = 4 * self.files[key]["shape"][1]
        values = array("f", data[offset*stride:(offset+1)*stride])
        if sys.byteorder != "little":
            values.byteswap()
        return values

    def check_all(self):
        for key in self.files:
            self._read(key)
        near = self.row("uneven", "logits", 8)
        expected = self.manifest["storage_drift"]["uneven/logits.p8.f32"][self.mode]
        # Mask controls and padding after reading the full raw row.
        top = second = None
        for token, value in enumerate(near[:151646]):
            if token == 151644:
                continue
            if top is None or value > near[top]:
                top, second = token, top
            elif second is None or value > near[second]:
                second = token
        margin = near[top] - near[second]
        if ((top, second) != (expected["top"], expected["second"])
                or margin != expected["margin"] or margin > 0.10):
            raise ValueError("missing expected near tie")
        return len(self.files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stored", "source"), default="stored")
    parser.add_argument("--root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        count = Anchors(args.mode, args.root).check_all()
    except (ValueError, OSError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(f"PASS {count} {args.mode} arrays, raw/chat IDs, 16+1 chunk, splits and near tie")
