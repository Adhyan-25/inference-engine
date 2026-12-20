"""Sequential integration checks. Only one process owns a loaded checkpoint at a time."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def run(command, prompt=b"", expected=0, stdout=subprocess.PIPE):
    result = subprocess.run(command, input=prompt, stdout=stdout, stderr=subprocess.PIPE, timeout=100)
    check(result.returncode == expected,
          f"{command} exited {result.returncode}, expected {expected}: {result.stderr!r}")
    return result


def main(consumer, cli, model):
    fixture = Path(__file__).resolve().parents[1] / "fixtures/text/qwen2.5-0.5b.json"
    data = fixture.read_bytes()
    check(hashlib.sha256(data).hexdigest() ==
          "d7041e23027f9e7a6aa77d1ac59eeac09632d172dc52f7b57a2d49e07e2401b3", "fixture changed")
    chinese = next(case for case in json.loads(data)["cases"] if case["name"] == "chinese")
    check(len(chinese["single_user"]["ids"]) == 33, "wrong chat fixture length")
    base = [cli, "--model", model]
    inspection = run([*base, "--inspect"])
    check(not inspection.stdout, "inspection leaked to stdout")
    for field in (b"layers=24", b"vocabulary=151936", b"weight_bytes=988065536",
                  b"context=4096", b"memory_bytes=1610612736", b"status=ok"):
        check(field in inspection.stderr.split(), f"missing {field} in {inspection.stderr!r}")
    for args, code, status in ((["--max-output", "0"], 2, b"invalid_input"),
                               (["--backend", "cuda"], 3, b"unsupported_profile"),
                               (["--memory-bytes", "1"], 5, b"out_of_memory")):
        result = run([*base, *args], b"Hello", code)
        check(not result.stdout and b"status=" + status in result.stderr.split(),
              f"bad error streams for {args}: {result.stderr!r}")

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        missing = run([cli, "--model", directory, "--inspect"], expected=4)
        check(not missing.stdout and b"status=corrupt_artifact" in missing.stderr,
              f"unclear missing checkpoint error: {missing.stderr!r}")
        api = run([consumer, model, directory])
        print(api.stdout.decode("ascii"), end="", flush=True)
        for name, prompt, backend in (("raw", b"Hello", "cpu"),
                                      ("chat", chinese["input"].encode("utf-8"), "auto")):
            report = re.search(rb"prompt=(\d+) chunk=(\d+) ids=(\d+) scores=151936 text=([0-9a-f]+) "
                               rb"status=length_limit", api.stdout.splitlines()[int(name == "chat")])
            check(report, f"missing {name} API report")
            scores = directory / f"cli-{name}.f32"
            result = run([*base, f"--{name}", "--max-output", "1", "--backend", backend,
                          "--memory-bytes", str(1536 << 20), "--ids", "--scores", scores], prompt)
            for field in (f"backend={backend}", "context=4096", "max_output=1",
                          "memory_bytes=1610612736", f"input={name}"):
                check(field.encode() in result.stderr.split(), f"missing {field} in {result.stderr!r}")
            check(result.stdout == bytes.fromhex(report[4].decode()), f"wrong {name} text {result.stdout!r}")
            ids = re.findall(rb"(?:^|\s)ids=([0-9,]+)(?=\s|$)", result.stderr)
            check(ids == [report[3]], f"wrong or duplicated {name} IDs: {result.stderr!r}")
            check(b"status=length_limit" in result.stderr, f"missing terminal: {result.stderr!r}")
            raw = scores.read_bytes()
            check(len(raw) == 151936 * 4 and raw == (directory / f"{name}.f32").read_bytes(),
                  f"API and CLI {name} scores differ")
            print(f"PASS {name} IDs, bytes and 151936 FP32 scores {hashlib.sha256(raw).hexdigest()}",
                  flush=True)

    # No reader exists before the child starts, so even a two-byte write fails.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        broken = run([*base, "--raw", "--max-output", "1"], b"Hello", 8, stdout=write_fd)
    finally:
        os.close(write_fd)
    check(b"output_failure" in broken.stderr, f"unclear broken pipe error: {broken.stderr!r}")
    print("PASS inspect, invalid input, unsupported backend, missing checkpoint, memory limit and broken pipe")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
