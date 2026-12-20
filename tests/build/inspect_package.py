"""Inspect the native Windows smoke payload before moving it to Server Core."""

from pathlib import Path
import re
import subprocess
import sys

SYSTEM = re.compile(
    r"(?:api-ms-win-(?:core|crt)-[a-z0-9-]+|kernel32|ntdll|userenv|ws2_32|bcryptprimitives|"
    r"advapi32|msvcrt|ucrtbase|bcrypt|ole32|shell32|user32|dbghelp)\.dll",
    re.IGNORECASE,
)


def check(machine, libraries, image, roots):
    if machine != "x86_64" or not libraries:
        raise ValueError("wrong or missing CPU target or import table")
    for name in libraries:
        if not SYSTEM.fullmatch(name):
            raise ValueError(f"unexpected import {name}")
    for root in roots:
        for form in (str(root), root.as_posix()):
            for encoding in ("utf-8", "utf-16le"):
                if form.encode(encoding) in image:
                    raise ValueError("embedded development path")


def controls():
    root = Path.cwd().resolve()
    for name, cpu, libs, data in [
        ("GPU", "x86_64", ["nvcuda.dll"], b""),
        ("machine", "aarch64", ["kernel32.dll"], b""),
        ("build path", "x86_64", ["kernel32.dll"], str(root).encode("utf-16le")),
    ]:
        try:
            check(cpu, libs, data, [root])
        except ValueError:
            print("Rejected", name)
        else:
            raise RuntimeError(f"missed {name} control")


def main(directory):
    controls()
    for name in ("api-consumer", "engine-diagnostic", "text-consumer"):
        path = directory / "bin" / (name + ".exe")
        result = subprocess.check_output(
            ["llvm-readobj", "--coff-imports", str(path)], text=True
        )
        arch = re.search(r"^Arch: (\S+)", result, re.M).group(1)
        imports = re.findall(r"^  Name: (\S+)", result, re.M)
        check(arch, imports, path.read_bytes(), [Path.cwd(), Path.home(), directory.resolve()])
        print(name, arch, *imports)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
