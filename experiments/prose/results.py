"""Aggregate canonical-token NLL on identical UTF-8 targets and paired recall."""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def aggregate(folder, arm, split, baseline=None):
    passages = read(ROOT / "benchmark" / f"{split}.json")
    result = read(folder / f"{arm}-{split}.json")["losses"]
    assert [r["id"] for r in result] == [r["id"] for r in passages]
    reference = (
        read(folder / f"{baseline}-{split}.json")["losses"] if baseline else result
    )
    assert all(
        r["id"] == c["id"] and r["bytes"] == c["bytes"] == len(p["target"].encode())
        for r, c, p in zip(result, reference, passages, strict=True)
    )
    domains = {}
    for domain in ("stories", "wiki"):
        rows = [
            (r["nll"], c["nll"], r["bytes"])
            for p, r, c in zip(passages, result, reference)
            if p["domain"] == domain
        ]
        n = sum(x[2] for x in rows)
        out = dict(loss=sum(x[0] for x in rows) / n, passages=len(rows), bytes=n)
        if baseline:
            # Resample whole passages and use the same draw for both models.
            rng = random.Random(4946)
            diffs = []
            for _ in range(4000):
                sample = rng.choices(rows, k=len(rows))
                diffs.append(
                    sum(c - r for r, c, _ in sample) / sum(n for _, _, n in sample)
                )
            diffs.sort()
            out.update(
                body_gain=sum(c - r for r, c, _ in rows) / n,
                gain_interval=[diffs[100], diffs[3899]],
            )
        domains[domain] = out
    return domains


def recall(folder, arm):
    pairs = read(folder / f"{arm}-cont.json")["pairs"]
    return {
        "answers": sum(p["correct"] for p in pairs),
        "total_answers": 2 * len(pairs),
        "both": sum(p["correct"] == 2 for p in pairs),
        "total_pairs": len(pairs),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("arm")
    p.add_argument("--baseline")
    a = p.parse_args()
    result = {
        split: aggregate(a.directory, a.arm, split, a.baseline)
        for split in ("dev", "test")
    }
    if (a.directory / f"{a.arm}-cont.json").exists():
        result["recall"] = recall(a.directory, a.arm)
    print(json.dumps(result, indent=2))
