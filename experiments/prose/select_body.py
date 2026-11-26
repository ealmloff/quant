"""Select groups of end-to-end updates on a training-text calibration sample.

A group includes its binary signs and thresholds. Keep an update when the
observed continuation NLL falls and it preserves correct counterfactual pairs.
The frozen candidate is the exact initial checkpoint for the gradient run.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

from restore_body import projections


def calibration(text, codec):
    rng = random.Random(99231)
    data = codec.read_bytes()
    pos, pieces = 6, set()
    while pos < len(data):
        size = data[pos]
        pieces.add(data[pos + 1 : pos + 1 + size])
        pos += size + 1
    prose, examples = [], []
    limit = text.stat().st_size * 8 // 10
    name = re.compile(rb" [A-Z][a-z]{1,18}\b")
    seen = set()
    with text.open("rb") as f:
        for _ in range(8192):
            f.seek(rng.randrange(limit - 4096))
            chunk = f.read(4096)
            start = chunk.find(b" ") + 1
            boundary = chunk.find(b" ", start + 72)
            end = chunk.find(b" ", boundary + 100)
            if 0 < start < boundary < end and len(prose) < 192:
                prose.append((chunk[start:boundary], chunk[boundary:end]))
            for match in name.finditer(chunk):
                target = match[0]
                before = chunk[max(0, match.start() - 72) : match.start()]
                before = before[before.find(b" ") :]
                if target not in pieces or target in seen and len(prose) < 192:
                    continue
                previous = list(name.finditer(before))
                if not any(
                    m[0] == target and m.end() + 4 < len(before) for m in previous
                ):
                    continue
                foils = sorted(seen - {m[0] for m in previous} - {target})
                seen.add(target)
                if foils and len(examples) < 64:
                    foil = rng.choice(foils)
                    swapped = name.sub(
                        lambda m: foil if m[0] == target else m[0], before
                    )
                    examples.append(
                        [
                            (prompt, value)
                            for prompt in (before, swapped)
                            for value in (target, foil)
                        ]
                    )
                    break
            if len(examples) == 64 and len(prose) == 192:
                break
    assert len(prose) == 192 and len(examples) == 64
    return prose, examples


def candidates(initial, learned):
    header, layers = projections(initial)
    assert header == projections(learned)[0]
    assert list(map(int, header.split()[:5])) == [2048, 7, 32, 1, 32]
    assert initial[: layers[0]["q"].start] == learned[: layers[0]["q"].start]
    width = int(header.split()[0])
    for i, layer in reversed(list(enumerate(layers))):
        stop = layers[i + 1]["q"].start - 8 if i + 1 < len(layers) else len(initial)
        yield f"block-{i+1}", [slice(layer["q"].start - 8, stop)]
        offset = layer["m2"].stop
        for key, rows in [
            ("q", 1),
            ("k", 1),
            ("v", 1),
            ("ao", 2),
            ("m1", 1),
            ("m2", 2),
        ]:
            span = layer[key]
            for part in range(rows):
                start = span.start + width * width // 8 * part
                threshold = offset + 4 * width * part
                yield f"{i+1}-{key}-{part}", [
                    slice(start, start + width * width // 8),
                    slice(threshold, threshold + 4 * width),
                ]
            offset += rows * 4 * width
        yield f"{i+1}-offsets", [slice(offset, stop)]


def fit(args):
    ordinary = bytearray(args.frozen.read_bytes())
    learned = args.learned.read_bytes()
    assert 1 <= args.jobs <= 8
    proposed = candidates(ordinary, learned)
    prose, pairs = calibration(args.text, args.codec)
    records = prose + [row for pair in pairs for row in pair]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint = root / "weights"
        manifests = []
        for i in range(args.jobs):
            start, end = (len(records) * k // args.jobs for k in (i, i + 1))
            manifest = root / f"calibration-{i}"
            manifest.write_text(
                "".join(p.hex() + "\t" + t.hex() + "\n" for p, t in records[start:end])
            )
            manifests.append(manifest)

        def shard(path):
            output = subprocess.check_output(
                [
                    str(args.binary),
                    f"codec={args.codec}",
                    f"contexts={args.contexts}",
                    "d=2048",
                    "ls=12",
                    "attchannels=0",
                    "previous=1",
                    "attfallback=1",
                    f"load={checkpoint}",
                    f"passages={path}",
                ],
                text=True,
            )
            return [float(line.split()[0]) for line in output.splitlines()]

        def score():
            checkpoint.write_bytes(ordinary)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                values = [v for batch in pool.map(shard, manifests) for v in batch]
            assert len(values) == len(records)
            n = len(prose)
            correct = {
                i // 4
                for i in range(0, len(values) - n, 4)
                if values[n + i] < values[n + i + 1]
                and values[n + i + 3] < values[n + i + 2]
            }
            return sum(values[:n]) / sum(len(t) for _, t in prose), correct

        best, protected = score()
        print(f"frozen {best:.6f} {len(protected)}/{len(pairs)}", flush=True)
        chosen = []
        for group, spans in proposed:
            if all(ordinary[s] == learned[s] for s in spans):
                continue
            saved = [ordinary[s] for s in spans]
            for s in spans:
                ordinary[s] = learned[s]
            loss, correct = score()
            accept = loss < best and protected <= correct
            if accept:
                best, protected = loss, correct
                chosen.append(group)
            else:
                for s, x in zip(spans, saved):
                    ordinary[s] = x
            print(group, f"{loss:.6f}", len(correct), accept, flush=True)
        args.output.write_bytes(ordinary)
        print(json.dumps(chosen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("frozen", "learned", "text", "codec", "contexts", "binary", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    fit(p.parse_args())
