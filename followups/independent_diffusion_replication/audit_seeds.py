"""Check fresh experiment IDs against the recorded seed inventory at the base."""

import json
import subprocess


def seed_ids(value, under_seed_key=False):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from seed_ids(item, under_seed_key or "seed" in key.lower())
    elif isinstance(value, list):
        for item in value:
            yield from seed_ids(item, under_seed_key)
    elif under_seed_key and type(value) is int:
        yield value


def audit(config):
    base = config["base_commit"]
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", base, "docs", "followups"], text=True
    ).splitlines()
    files = [name for name in names if name.endswith(".json")]
    prior = set(config["source_only_prior_seeds"])
    for path in files:
        data = json.loads(subprocess.check_output(["git", "show", f"{base}:{path}"]))
        prior.update(seed_ids(data))

    a, c = config["A_seeds"], config["C_seeds"]
    boot = list(config["bootstrap"]["seeds"].values())
    proposed = a + c + boot
    if len(a) != 80 or len(c) != 80 or len(proposed) != len(set(proposed)):
        raise RuntimeError("Expected 80 unique A IDs and 80 disjoint C IDs, plus two distinct bootstrap seeds.")
    collisions = sorted(prior & set(proposed))
    if collisions:
        raise RuntimeError(f"Prior seed collisions: {collisions}")
    return {"prior_json_files_scanned": len(files), "distinct_prior_seed_integers": len(prior),
            "proposed_A_ids": len(a), "proposed_C_ids": len(c), "collisions": collisions}
