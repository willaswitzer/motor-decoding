"""Check that an arm's minival and test tags differ only in PHASE (spec falcon-m2-v4), and record them.

    python falcon/check_phase_tags.py ARM_TAG MINIVAL_TAG TEST_TAG --arm a --out results/falcon_m2_phase_tags.json

Reads `docker image inspect` of the three tags. Fails unless:
  - the three RootFS.Layers lists are identical and nonempty;
  - the minival tag's environment is the arm tag's plus PHASE=minival, and the test tag's is the arm tag's plus
    PHASE=test (no other variable added, removed or changed; the arm tag has no PHASE);
  - every other config field, and the OS and architecture (linux/amd64), are equal across the three.
Prints how many layers and config fields it compared; zero of either is a failure. On success it writes the arm's
record (both image IDs, the shared layer list) into --out, keeping other arms' records.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

PHASES = ["minival", "test"]


def env_dict(env_list):
    out = {}
    if env_list is None:
        return out
    for item in env_list:
        key, _, value = item.partition("=")
        out[key] = value
    return out


def compare(arm, minival, test):
    """arm, minival, test: `docker image inspect` dicts. Returns (problems, n_layers, n_fields)."""
    problems = []
    layers = arm.get("RootFS", {}).get("Layers") or []
    n_layers = len(layers)
    if n_layers == 0:
        problems.append("arm tag has no layers")
    images = {"minival": minival, "test": test}
    for phase in PHASES:
        other = images[phase].get("RootFS", {}).get("Layers") or []
        if other != layers:
            problems.append(f"{phase} tag layers differ from the arm tag's ({len(other)} vs {n_layers})")
    for key in ["Os", "Architecture"]:
        for phase in PHASES:
            if images[phase].get(key) != arm.get(key):
                problems.append(f"{phase} tag {key} {images[phase].get(key)} vs {arm.get(key)}")
    if arm.get("Os") != "linux" or arm.get("Architecture") != "amd64":
        problems.append(f"platform {arm.get('Os')}/{arm.get('Architecture')}, expected linux/amd64")

    arm_cfg = arm.get("Config") or {}
    fields = set(arm_cfg.keys())
    for phase in PHASES:
        for key in (images[phase].get("Config") or {}).keys():
            fields.add(key)
    fields.discard("Env")
    n_fields = 0
    for key in sorted(fields):
        n_fields = n_fields + 1
        for phase in PHASES:
            value = (images[phase].get("Config") or {}).get(key)
            if value != arm_cfg.get(key):
                problems.append(f"{phase} tag config {key} differs: {value!r} vs {arm_cfg.get(key)!r}")
    if n_fields == 0:
        problems.append("no config fields compared")

    arm_env = env_dict(arm_cfg.get("Env"))
    if "PHASE" in arm_env:
        problems.append(f"arm tag sets PHASE={arm_env['PHASE']}")
    for phase in PHASES:
        env = env_dict((images[phase].get("Config") or {}).get("Env"))
        expected = dict(arm_env)
        expected["PHASE"] = phase
        if env != expected:
            keys = set(env.keys()) | set(expected.keys())
            for key in sorted(keys):
                if env.get(key) != expected.get(key):
                    problems.append(f"{phase} tag env {key}={env.get(key)!r}, expected {expected.get(key)!r}")
    return problems, n_layers, n_fields


def inspect(tag):
    out = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, text=True, check=True).stdout
    items = json.loads(out)
    if len(items) != 1:
        raise SystemExit(f"{tag}: inspect returned {len(items)} images, expected 1")
    return items[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_tag")
    ap.add_argument("minival_tag")
    ap.add_argument("test_tag")
    ap.add_argument("--arm", choices=["a", "b", "c", "d"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arm = inspect(a.arm_tag)
    minival = inspect(a.minival_tag)
    test = inspect(a.test_tag)
    problems, n_layers, n_fields = compare(arm, minival, test)
    print(f"arm {a.arm}: compared {n_layers} layers x 3 tags and {n_fields} config fields plus Env")
    if problems:
        for p in problems:
            print("FAIL:", p)
        sys.exit(1)
    if minival["Id"] == test["Id"]:
        print("FAIL: minival and test tags have the same image ID")
        sys.exit(1)
    record = {
        "arm_tag": a.arm_tag, "arm_id": arm["Id"],
        "minival_tag": a.minival_tag, "minival_id": minival["Id"],
        "test_tag": a.test_tag, "test_id": test["Id"],
        "n_layers": n_layers, "layers": arm["RootFS"]["Layers"], "n_config_fields": n_fields,
        "platform": f"{arm['Os']}/{arm['Architecture']}",
    }
    out = Path(a.out)
    records = {}
    if out.exists():
        records = json.loads(out.read_text())
    records[a.arm] = record
    out.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
    print(f"PASS arm {a.arm}: tags differ only in PHASE; minival {minival['Id'][:19]} test {test['Id'][:19]}")


if __name__ == "__main__":
    main()
