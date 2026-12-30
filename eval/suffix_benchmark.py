"""Reproduce the four suffix fits and rescore the serialized checkpoints.

Run from the repository root. Pin the process to one CPU to reproduce timing.
The output directory is new so published checkpoints cannot be overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess


SETTINGS = {
    "compact": "cost=3 gain=4 rounds=3 order=6 tree=0.1",
    "middle": "cost=1.8 gain=3 rounds=5 order=7 families=3 tree=0.03",
    "wide": "cost=0.9 gain=3 rounds=5 order=8 families=3 tree=0.03",
    "largest": "cost=0.35 gain=2 rounds=7 order=8 families=3 tree=0.02",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", default="bt-egg/release/suffix_gates")
    parser.add_argument("--models", choices=SETTINGS, nargs="+", default=list(SETTINGS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = [int(s) for s in Path("eval/float-b128-windows.txt").read_text().split()]
    results = []
    for name in args.models:
        path = args.out / f"{name}.weights"
        settings = ["bits=0", "schedule=coarse", *SETTINGS[name].split()]
        command = [args.binary, "dev=0", *settings, f"out={path}"]
        line = subprocess.check_output(command, text=True).split()
        fit = dict(zip(line[::2], line[1::2]))
        windows = path.with_suffix(".windows")
        line = subprocess.check_output(
            [args.binary, "dev=0", f"load={path}", f"windowloss={windows}", "bench=200"],
            text=True).split()
        assert float(line[-1]) == float(fit["loss"])
        instances = [s.split() for s in windows.read_text().splitlines()]
        assert [int(s) for s, _ in instances[:len(manifest)]] == manifest
        full = [float(x) for _, x in instances[len(manifest):]]
        results.append(dict(name=name, settings=settings, paired=float(fit["loss"]),
                            full=statistics.mean(full), seconds=float(fit["seconds"]),
                            bytes=path.stat().st_size, inference_us=float(line[1]),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        (args.out / "runs.json").write_text(json.dumps(results, indent=2) + "\n")
        print(results[-1], flush=True)


if __name__ == "__main__":
    main()
