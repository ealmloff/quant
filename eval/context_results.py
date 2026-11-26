"""Verify and publish standalone context runs from context_benchmark.py."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from context_reference import check


def paired_gain(losses, control):
    binary = np.loadtxt(losses)
    other = np.loadtxt(control)
    np.testing.assert_array_equal(binary[:, 0], other[:, 0])
    delta = other[:, 1] - binary[:, 1]
    # Resample contiguous groups of 64 validation windows (2,048 characters).
    blocks = [delta[i : i + 64] for i in range(0, len(delta), 64)]
    rng = np.random.default_rng(7)
    draws = rng.integers(len(blocks), size=(5000, len(blocks)))
    totals = np.array([b.sum() for b in blocks])
    sizes = np.array([len(b) for b in blocks])
    interval = np.quantile(totals[draws].sum(1) / sizes[draws].sum(1), [0.025, 0.975])
    return dict(delta=float(delta.mean()), ci95=interval.tolist())


def publish(sources, destination, catalog):
    rows = []
    for root in sources:
        cases = sorted(root.glob("*/result.json"))
        if not cases:
            raise ValueError(f"no completed runs in {root}")
        for case in cases:
            run = case.parent
            row = json.loads(case.read_text())
            budget = row["context_budget"]
            vocab = root / f"ctx{budget}.bin"
            checkpoint = run / row["checkpoint"]
            assert (
                checkpoint.stat().st_size + vocab.stat().st_size == row["stored_bytes"]
            )
            out = destination / str(budget) / run.name
            out.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(vocab, out.parent / vocab.name)
            shutil.copyfile(checkpoint, out / checkpoint.name)
            for file in run.glob("*.tsv"):
                shutil.copyfile(file, out / file.name)
            row["checkpoint_sha256"] = hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            row["vocabulary_sha256"] = hashlib.sha256(vocab.read_bytes()).hexdigest()
            if row["kind"] == "binary":
                row["reference_windows"] = check(
                    checkpoint, vocab, run / "shared.tsv", 32
                )
                controls = {
                    k.parent.name: k.parent / "full.tsv"
                    for k in cases
                    if k.parent.name.startswith("fp4-")
                }
                controls.update(
                    {
                        k: Path("experiments/pieces") / k / "full.tsv"
                        for k in ["prior2k", "prior4k"]
                    }
                )
                controls.update(
                    block_bypass=run / "bypass.tsv", self_only=run / "self.tsv"
                )
                row["full_gain"] = {
                    name: paired_gain(run / "full.tsv", path)
                    for name, path in controls.items()
                }
            rows.append(row)
            print(budget, run.name, flush=True)
    if catalog.exists():
        rows.extend(r for r in json.loads(catalog.read_text()) if r.get("study") == "300M")
    catalog.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument(
        "--destination", type=Path, default=Path("experiments/contexts")
    )
    parser.add_argument(
        "--catalog", type=Path, default=Path("web/context-results.json")
    )
    args = parser.parse_args()
    publish(args.sources, args.destination, args.catalog)
