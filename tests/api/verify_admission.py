"""Pass only the verified, bounded tokenizer snapshot to the admission test."""

from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/assets"))
from verify import WEIGHTS, bounded, manifest, verify_file

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "tokenizer.json"
    entry = manifest()["files"][path.name]
    path.write_bytes(bounded(WEIGHTS / path.name, entry["bytes"]))
    verify_file(path, entry)
    subprocess.run([Path(sys.argv[1]).resolve()], cwd=tmp, check=True)
