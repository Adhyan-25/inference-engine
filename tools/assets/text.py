"""Reproduce the pinned prompt oracle without importing the engine or its adapter."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import unicodedata

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from verify import ROOT, WEIGHTS, bounded, manifest


OUTPUT = ROOT / "tests/fixtures/text/qwen2.5-0.5b.json"
PACKAGES = {"tokenizers": "0.21.4", "Jinja2": "3.1.6", "MarkupSafe": "3.0.3"}
CASES = {
    "english": "Hello",
    "spaces": "  two   spaces  ",
    "line_endings": "one\r\ntwo\nthree\r",
    "accents": "café cafe\u0301",
    "hindi_emoji": "नमस्ते 🫠",
    "chinese": "你好，世界！",
    "code": "def add(a, b):\n    return a + b\n",
    "words": "The quick brown fox jumps over the lazy dog.",
}
HELLO_CHAT = [
    151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13,
    1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 9707, 151645,
    198, 151644, 77091, 198,
]


def generate():
    if platform.python_implementation() != "CPython" or platform.python_version() != "3.13.18":
        raise ValueError("use CPython 3.13.18")
    for package, version in PACKAGES.items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"expected {package}=={version}")
    pinned = manifest()

    def metadata(name):
        entry = pinned["files"][name]
        data = bounded(WEIGHTS / name, entry["bytes"])
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"changed {name}")
        return data

    tokenizer = Tokenizer.from_buffer(metadata("tokenizer.json"))
    config = json.loads(metadata("tokenizer_config.json"))
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        config["chat_template"]
    )

    def encode(prompt):
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if decoded != unicodedata.normalize("NFC", prompt):
            raise ValueError("unexpected normalization")
        return {"normalized": decoded, "ids": ids}

    cases = []
    for name, text in CASES.items():
        rendered = template.render(
            messages=[{"role": "user", "content": text}], tools=None, add_generation_prompt=True
        )
        raw = encode(text)
        chat = {"rendered": rendered, **encode(rendered)}
        if name == "english" and (raw["ids"] != [9707] or chat["ids"] != HELLO_CHAT):
            raise ValueError("Hello anchor mismatch")
        cases.append({"name": name, "input": text, "raw": raw, "single_user": chat})

    ids = encode("🫠")["ids"]
    decoder = DecodeStream(skip_special_tokens=False)
    fragments = [decoder.step(tokenizer, token) for token in ids]
    if fragments != [None, None, "🫠"]:
        raise ValueError("expected one complete character after three token events")
    return {
        "repository": pinned["repository"],
        "revision": pinned["revision"],
        "oracle": {"CPython": platform.python_version(), **PACKAGES},
        "cases": cases,
        "stream": {"ids": ids, "fragments": fragments},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="deliberately replace the fixture")
    args = parser.parse_args()
    data = (json.dumps(generate(), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_bytes(data)
    if bounded(OUTPUT, 65536) != data:
        parser.exit(1, "Text fixture differs from the independent oracle\n")
    print(f"{len(CASES)} raw and single-user cases, three streaming events")
    print(OUTPUT.name, len(data), hashlib.sha256(data).hexdigest())
