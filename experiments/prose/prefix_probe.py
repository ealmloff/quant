"""Swap only the early context of a natural continuation on previously unused documents."""

import argparse
import json
import random
from pathlib import Path

from benchmark import passages, reference

ROOT = Path(__file__).resolve().parent


def tokenizer(codec):
    data = codec.read_bytes()
    assert data[:4] == b"PCD1"
    pos, pieces = 6, {}
    while pos < len(data):
        size = data[pos]
        pieces[data[pos + 1 : pos + size + 1]] = len(pieces)
        pos += 1 + size
    assert all(bytes([i]) in pieces for i in range(256))
    longest = max(map(len, pieces))

    def split(raw):
        tokens = []
        while raw:
            n = min(longest, len(raw))
            while raw[:n] not in pieces:
                n -= 1
            piece = raw[:n]
            tokens.append((piece, 1 if pieces[piece] < data[5] else 2))
            raw = raw[n:]
        return tokens

    return split


def window(row, split):
    # Prefer a target starting near the published passage boundary. All three
    # endpoints must be complete wordpieces and all fragments valid UTF-8.
    text = (row["prompt"] + row["target"]).encode()
    offsets = {0: 0}
    nbytes = ncodes = 0
    for piece, size in split(text):
        ncodes += size
        nbytes += len(piece)
        offsets[ncodes] = nbytes
    for i in sorted(
        offsets, key=lambda j: abs(offsets[j] - len(row["prompt"].encode()))
    ):
        if not all(j in offsets for j in (i - 20, i - 8, i + 8)):
            continue
        a, b, c, d = [offsets[j] for j in (i - 20, i - 8, i, i + 8)]
        if not (text[b : b + 1] == text[c : c + 1] == b" "):
            continue
        prefix, suffix, target = text[a:b], text[b:c], text[c:d]
        try:
            (prefix + suffix + target).decode()
            prefix.decode()
        except UnicodeDecodeError:
            continue
        if split(prefix + suffix) == split(prefix) + split(suffix) and [
            sum(size for _, size in split(part)) for part in (prefix, suffix, target)
        ] == [12, 8, 8]:
            return prefix, suffix, target


def build(data, output):
    excluded = {
        r["id"]
        for split in ("dev", "test", "confirm", "audit")
        for r in json.loads((ROOT / "benchmark" / f"{split}.json").read_text())
    }
    docs = passages(data, "test", 192, excluded=excluded, seed=715903)
    tokenize = tokenizer(ROOT / "coordinate-seven/pieces.bin")
    rows = []
    for domain in ("stories", "wiki"):
        windows = []
        for doc in docs:
            if doc["domain"] == domain and (parts := window(doc, tokenize)):
                windows.append((doc["id"], *parts))
        for pair in range(64):
            first = windows.pop()
            _, a, sa, _ = first
            j = next(
                i
                for i, (_, b, sb, _) in enumerate(windows)
                if a != b
                and tokenize(b + sa) == tokenize(b) + tokenize(sa)
                and tokenize(a + sb) == tokenize(a) + tokenize(sb)
            )
            second = windows.pop(j)
            for original, donor in [(first, second), (second, first)]:
                doc_id, prefix, suffix, target = original
                for kind, start in [("original", prefix), ("swapped", donor[1])]:
                    rows.append(
                        dict(
                            domain=domain,
                            id=f"{doc_id}.{kind}",
                            donor=donor[0],
                            pair=pair,
                            prompt=(start + suffix).decode(),
                            target=target.decode(),
                        )
                    )
    output.write_text(json.dumps(rows, ensure_ascii=False) + "\n")


def compare(rows, output, baseline=None):
    def contributions(path):
        losses = json.loads(path.read_text())["losses"]
        assert len(losses) == len(rows) and all(
            r["id"] == x["id"] and len(r["target"].encode()) == x["bytes"]
            for r, x in zip(rows, losses)
        )
        return [
            (b["nll"] - a["nll"], a["bytes"]) for a, b in zip(losses[::2], losses[1::2])
        ]

    scores = contributions(output)
    control = contributions(baseline) if baseline else None
    result = {}
    for domain in ("stories", "wiki"):
        groups = {}
        for i, row in enumerate(rows[::2]):
            if row["domain"] != domain:
                continue
            loss, size = scores[i]
            if control:
                loss -= control[i][0]
            pair = groups.setdefault(row["pair"], [0, 0])
            pair[0] += loss
            pair[1] += size
        group = list(groups.values())

        def mean(sample):
            return sum(v for v, _ in sample) / sum(n for _, n in sample)

        rng = random.Random(95231)
        draws = sorted(mean(rng.choices(group, k=len(group))) for _ in range(4000))
        result[domain] = dict(gain=mean(group), interval=[draws[100], draws[3899]])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    args = p.add_mutually_exclusive_group(required=True)
    args.add_argument("--build", type=Path, metavar="DATA")
    args.add_argument("--gpt2", type=Path, metavar="MODEL")
    args.add_argument("--compare", type=Path, metavar="SCORES")
    p.add_argument("--output", type=Path)
    p.add_argument("--baseline", type=Path)
    a = p.parse_args()
    if a.build:
        build(a.build, a.manifest)
    else:
        rows = json.loads(a.manifest.read_text())
        if a.gpt2:
            a.output.write_text(json.dumps(reference(a.gpt2, rows, False)))
        else:
            print(json.dumps(compare(rows, a.compare, a.baseline), indent=2))
