"""Exercise actual public fixture IDs without loading the numerical oracle."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"


def read(name, digest):
    data = (FIXTURES / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected fixture {name}")
    return json.loads(data)


uneven = read("qwen/inputs.json", "08564bd3e9b667c33c7611d2eb117214f6edca7e55413aa43bed99d5c7741b83")
text = read("text/qwen2.5-0.5b.json", "d7041e23027f9e7a6aa77d1ac59eeac09632d172dc52f7b57a2d49e07e2401b3")
chat = next(case["single_user"] for case in text["cases"] if case["name"] == "chinese")
ids = uneven["uneven"]["ids"] + chat["ids"]
subprocess.run([sys.argv[1]], input=" ".join(map(str, ids)) + "\n", text=True, cwd=ROOT, check=True)
