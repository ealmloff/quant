"""Compare a suffix checkpoint's window losses with a matched transformer run."""
import argparse
import json
from pathlib import Path
import random
import statistics


def compare(windows, control):
    manifest = [int(s) for s in Path("eval/float-b128-windows.txt").read_text().split()]
    rows = [line.split() for line in windows.read_text().splitlines()]
    count = len(manifest)
    assert [int(s) for s, _ in rows[:count]] == manifest
    full = control["full_window_losses"]
    assert [int(s) for s, _ in rows[count:]] == list(range(0, len(full)*32, 32))
    assert control["done"] and len(control["window_losses"]) == count
    shared = statistics.mean(control["window_losses"])
    assert abs(shared - control["val"][-1]) < 1e-5
    # Resample contiguous blocks to account for correlated nearby characters.
    # Weight the final partial block by its actual length.
    diff = [f-float(b) for f, (_, b) in zip(full, rows[count:])]
    blocks = [diff[i:i+64] for i in range(0, len(diff), 64)]
    blocks = [(sum(b), len(b)) for b in blocks]
    rng = random.Random(7)
    draws = []
    for _ in range(5000):
        sample = rng.choices(blocks, k=len(blocks))
        draws.append(sum(x for x, _ in sample)/sum(n for _, n in sample))
    draws.sort()
    return dict(rep=control["rep"], width=control["d"], seed=control["seed"],
                loss=shared, full_loss=statistics.mean(full),
                binary_shared_loss=statistics.mean(float(b) for _, b in rows[:count]),
                seconds=control["secs_at"][-1], full_advantage=statistics.mean(diff),
                block_characters=2048, full_advantage_ci95=[draws[125], draws[4874]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.windows, json.loads(args.control.read_text())), indent=2))
