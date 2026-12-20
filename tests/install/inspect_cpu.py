"""Reject toolchain leakage, GPU imports, stray assets and missing notices."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/build"))
from inspect_package import check, controls

controls()
package = Path(sys.argv[1]).resolve()
binary = package / "bin/inference.exe"
if list(binary.parent.iterdir()) != [binary] or any(package.rglob("*.safetensors")):
    raise ValueError("unexpected CPU payload")
for doc in ("CLI.md", "MODEL.md", "NOTICE.md", "model-manifest.json", "notices/LLVM-MinGW.txt",
            "notices/rust/COPYRIGHT-library.html", "notices/rust-licenses.tsv"):
    if not (package / doc).stat().st_size:
        raise ValueError(f"empty notice {doc}")
result = subprocess.check_output(["llvm-readobj", "--coff-imports", binary], text=True)
arch = re.search(r"^Arch: (\S+)", result, re.MULTILINE).group(1)
libraries = re.findall(r"^  Name: (\S+)", result, re.MULTILINE)
check(arch, libraries, binary.read_bytes(), [ROOT, Path.home(), package])
print("PASS installed CPU", arch, *libraries)
