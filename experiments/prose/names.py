"""Counterfactual name recall in held-out story passages with recent repeated names."""

import argparse
import json
import random
import re
from pathlib import Path

from benchmark import reference
from score import score

ROOT = Path(__file__).resolve().parent


def examples(manifest=ROOT / "benchmark/test.json"):
    data = (ROOT / "word/pieces.bin").read_bytes()
    pieces = set()
    pos = 6
    while pos < len(data):
        size = data[pos]
        pieces.add(data[pos + 1 : pos + 1 + size])
        pos += size + 1
    longest = max(map(len, pieces))

    def tokenize(text):
        raw = text.encode()
        out = []
        while raw:
            k = min(longest, len(raw))
            while raw[:k] not in pieces:
                k -= 1
            out.append(raw[:k])
            raw = raw[k:]
        return out

    names = sorted(
        x
        for x in (
            "Alice Amy Anna Ava Ben Bob Daisy Emma Jack James Jane Joe John Katie Leo Lily Lucy "
            "Max Mia Molly Oliver Sam Sara Sophie Tim Timmy Tom Tommy Zoe"
        ).split()
        if (" " + x).encode() in pieces
    )
    matches = re.compile(r" (?P<name>" + "|".join(names) + r")\b")
    rows = []
    for story in json.loads(manifest.read_text()):
        if story["domain"] != "stories":
            continue
        passage = story["prompt"] + story["target"]
        for match in matches.finditer(passage):
            prefix = passage[: match.start()]
            name = match["name"]
            # Use a fresh tape of at most 16 complete pieces; both versions
            # must retain exactly the same prefix and differ only in identity.
            tokens = tokenize(prefix)[-16:]
            target = (" " + name).encode()
            if target not in tokens[:-2]:
                continue
            try:
                prompt = b"".join(tokens).decode()
            except UnicodeDecodeError:
                continue
            rng = random.Random(story["id"])
            foils = [x for x in names if x not in passage and x != name]
            rng.shuffle(foils)
            for alt in foils:
                foil = (" " + alt).encode()
                swapped = re.sub(r" " + name + r"\b", " " + alt, prompt)
                if tokenize(swapped) == [
                    foil if tok == target else tok for tok in tokens
                ]:
                    break
            else:
                continue
            for p in (prompt, swapped):
                for t in (name, alt):
                    rows.append(
                        dict(
                            domain="stories",
                            id=f"{story['id']}.{len(rows)%4}",
                            prompt=p,
                            target=" " + t,
                        )
                    )
            break
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmark/test.json")
    parser.add_argument("--gpt2", type=Path)
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    rows = examples(args.manifest)
    if args.gpt2:
        result = reference(args.gpt2, rows, False)
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            scored = Path(tmp) / "losses"
            score(Path(args.command[0]), args.command[1:], rows, scored, False)
            result = json.loads(scored.read_text())
    vals = result["losses"]
    for row, loss in zip(rows, vals, strict=True):
        assert row["id"] == loss["id"]
        row["nll"] = loss["nll"]
    pairs = []
    for i in range(0, len(rows), 4):
        aa, ab, ba, bb = [x["nll"] for x in rows[i : i + 4]]
        pairs.append(
            dict(
                rows=rows[i : i + 4],
                correct=int(aa < ab) + int(bb < ba),
                interaction=ab + ba - aa - bb,
            )
        )
    args.out.write_text(json.dumps(pairs, indent=2) + "\n")
    print(
        f"{sum(p['correct']==2 for p in pairs)}/{len(pairs)} pairs correct in both directions"
    )
