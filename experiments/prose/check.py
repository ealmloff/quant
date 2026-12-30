"""Unpack word-piece checkpoints, audit body changes and independently score prefixes."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from piece_reference import Reference


def check(codec, trained, frozen, binary, rows):
    raw = codec.read_bytes()
    sig = 0xCBF29CE484222325
    for b in raw:
        sig = ((sig ^ b) * 0x100000001B3) % (1 << 64)
    words = {}
    off = 6
    while off < len(raw):
        n = raw[off]
        words[raw[off + 1 : off + 1 + n]] = len(words)
        off += n + 1
    lengths = sorted(set(map(len, words)), reverse=True)

    def encode(s):
        buf = s.encode()
        ids = []
        while buf:
            word = next(buf[:k] for k in lengths if buf[:k] in words)
            ids.append(words[word])
            buf = buf[len(word) :]
        return ids

    vocab = SimpleNamespace(signature=sig, size=len(words))
    learned, control = [
        Reference(path, vocab, context=True, outputs=vocab.size)
        for path in (trained, frozen)
    ]
    audit = []
    for lb, cb in zip(learned.blocks, control.blocks):
        q, k, v = np.split(lb[0] != cb[0], 3)
        audit.append(
            [
                int(x.sum())
                for x in (q, k, v, *(a != b for a, b in zip(lb[1:4], cb[1:4])))
            ]
        )
    samples = [rows[0], rows[len(rows) // 2]]
    import tempfile, subprocess

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "passages"
        path.write_text(
            "".join(
                s["prompt"].encode().hex() + "\t" + s["target"].encode().hex() + "\n"
                for s in samples
            )
        )
        for model, checkpoint in zip((learned, control), (trained, frozen)):
            result = subprocess.check_output(
                [
                    str(binary),
                    "d=128",
                    "ls=1",
                    "attchannels=12",
                    "previous=1",
                    "attfallback=1",
                    f"wordcodec={codec}",
                    f"load={checkpoint}",
                    f"passages={path}",
                ],
                text=True,
            )
            for row, line in zip(samples, result.splitlines(), strict=True):
                tape = []

                def push(id):
                    if len(tape) == 32:
                        del tape[:16]
                    tape.append(id)

                for i in encode(row["prompt"]):
                    push(i)
                loss = 0.0
                for y in encode(row["target"]):
                    logits = model(torch.tensor([tape]))[0, -1].double().numpy()
                    logits -= logits.max()
                    prob = np.exp(logits)
                    prob /= prob.sum()
                    np.testing.assert_allclose(prob.sum(), 1.0, rtol=0, atol=1e-14)
                    loss -= np.log(prob[y])
                    push(y)
                np.testing.assert_allclose(
                    float(line.split()[0]), loss, rtol=0, atol=2e-5
                )
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("codec", "learned", "frozen", "binary", "passages"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(
        check(
            a.codec, a.learned, a.frozen, a.binary, json.loads(a.passages.read_text())
        )
    )
