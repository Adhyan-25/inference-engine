"""Offline verification of the exact local Qwen2.5-0.5B-Instruct snapshot."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "assets/manifests/qwen2.5-0.5b.json"
WEIGHTS = ROOT / "assets/weights/qwen2.5-0.5b"
MANIFEST_SHA256 = "3067e2119bdeeeae6a1e665a32e9e15f349985556ff5de72474280518b5f8129"
BUFFER_SIZE = 1 << 20


def bounded(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name} exceeds {limit} bytes")
    return data


def manifest(path=MANIFEST):
    data = bounded(path, 8192)
    # Pin the revision and the entire file list before trusting names or sizes.
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("changed model manifest")
    return json.loads(data)


def verify_file(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"{path.name}: missing, nonregular or incorrect length")
    digest = hashlib.sha256()
    buffer = bytearray(BUFFER_SIZE)
    total = 0
    with path.open("rb") as stream:
        while n := stream.readinto(buffer):
            total += n
            if total > entry["bytes"]:
                raise ValueError(f"{path.name}: grew during verification")
            digest.update(memoryview(buffer)[:n])
    if total != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"{path.name}: SHA-256 mismatch")


def verify(directory):
    pinned = manifest()
    print(pinned["repository"], pinned["revision"])
    for name, entry in pinned["files"].items():
        verify_file(directory / name, entry)
        print(name, entry["bytes"], entry["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=WEIGHTS)
    try:
        verify(parser.parse_args().directory)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Verification failed: {exc}\n")
