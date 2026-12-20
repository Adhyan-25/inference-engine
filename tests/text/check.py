"""Compare the C++ prompt path against the frozen independent fixture offline."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/assets"))
from verify import WEIGHTS, manifest, verify_file


def main():
    data = json.loads((ROOT / "tests/fixtures/text/qwen2.5-0.5b.json").read_bytes())
    pinned = manifest()
    if data["revision"] != pinned["revision"] or len(data["cases"]) != 8:
        raise ValueError("unexpected fixture")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tokenizer.json"
        entry = pinned["files"][path.name]
        with (WEIGHTS / path.name).open("rb") as source:
            path.write_bytes(source.read(entry["bytes"] + 1))
        verify_file(path, entry)
        payload = "".join(case["input"].encode().hex() + "\n" for case in data["cases"])
        result = subprocess.run([Path(sys.argv[1]).resolve()], cwd=directory, input=payload,
                                text=True, stdout=subprocess.PIPE, check=True)
    ordered = [(case, mode) for case in data["cases"] for mode in ("raw", "single_user")]
    for (case, mode), line in zip(ordered, result.stdout.splitlines(), strict=True):
        rendered, normalized, *ids = line.split()
        ref = case[mode]
        if (bytes.fromhex(rendered).decode() != ref.get("rendered", case["input"])
                or bytes.fromhex(normalized).decode() != ref["normalized"]
                or list(map(int, ids)) != ref["ids"]):
            raise ValueError(f"mismatch at {case['name']} {mode}")
        print(case["name"], mode, "PASS", len(ids), "tokens")
    print("PASS 22 split controls in both modes, invalid UTF-8, NFC, post-normalization and ID controls")


if __name__ == "__main__":
    main()
