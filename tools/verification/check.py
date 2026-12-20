"""Check the current handoff against local evidence, source files and plan edges."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/superpowers/plans/engine-v3"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    handoff = read(PLAN / "handoff.json")
    current = dict(zip(handoff["completed_tasks"], handoff["completed_evidence"], strict=True))
    if len(current) != len(handoff["completed_tasks"]):
        raise ValueError("Duplicate task")
    for task, run_id in current.items():
        declared, _, suffix = run_id.partition("-")
        profile, _, attempt = suffix.rpartition("-")
        if declared != task or not attempt.isdecimal() or profile not in handoff.get(
            "evidence_profiles", [handoff["profile"]]
        ):
            raise ValueError(f"Malformed run ID at {task}")
        directory = ROOT / "evidence" / task / profile / attempt
        record = read(directory / "record.json")
        spec = read(PLAN / "tasks" / f"{task}.json")
        route = read(PLAN / "routes" / (record["route"] + ".json"))
        if (record["task"], record["profile"], record["run_id"]) != (task, profile, run_id):
            raise ValueError(f"Evidence scope mismatch at {task}")
        if record["execution_status"] != "passed" or not record["checks"] or any(
            check["status"] != "passed" for check in record["checks"]
        ):
            raise ValueError(f"Unverified result at {task}")
        prerequisites = set(spec["requires"]) | set(route.get("also_requires", {}).get(task, []))
        if {current[p] for p in prerequisites} != set(record["prerequisite_results"]):
            raise ValueError(f"Stale prerequisite at {task}")
        for entry in record["inputs"]["file_digests"]:
            name, digest = entry.rsplit(" sha256:", 1)
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed input at {task}: {name}")
        for artifact in record["raw_artifacts"]:
            data = (directory / artifact).read_bytes()
            if not data or hashlib.sha256(data).hexdigest() != record["raw_sha256"][artifact]:
                raise ValueError(f"Missing or changed result at {task}: {artifact}")
    for name in handoff["completed_routes"]:
        route = read(PLAN / "routes" / f"{name}.json")
        if set(route["order"]) - current.keys():
            raise ValueError(f"Incomplete route {name}")
    route = read(PLAN / handoff["default_route"])
    first = next((i for i in route["order"] if i not in current), None)
    if handoff["next"] != (f"tasks/{first}.json" if first else None):
        raise ValueError(f"Next unresolved task is {first}")
    print(f"Verified {len(current)} current records, prerequisites, inputs and raw artifacts.")
    print(f"Next on {route['route']}: {first}")


if __name__ == "__main__":
    verify()
