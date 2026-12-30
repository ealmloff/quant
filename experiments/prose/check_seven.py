"""Compare a seeded 300M checkpoint with independent signed matrix products."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from context_reference import unpack
from context_vocab import ContextVocab
from piece_reference import Reference


def verify(codec, contexts, path, binary, settings):
    data = codec.read_bytes()
    assert data[:4] == b"PCD1"
    v, short = data[4:6]
    vocab = ContextVocab(contexts, bytes(range(v)))
    pieces = {}
    pos = 6
    while pos < len(data):
        n = data[pos]
        pieces[data[pos + 1 : pos + 1 + n]] = len(pieces)
        pos += n + 1
    longest = max(map(len, pieces))

    def encode(text):
        raw = text.encode()
        codes = []
        while raw:
            n = min(len(raw), longest)
            while raw[:n] not in pieces:
                n -= 1
            i = pieces[raw[:n]]
            codes.extend(
                [i] if i < short else [short + (i - short) // v, (i - short) % v]
            )
            raw = raw[n:]
        return codes

    cmd = [
        str(binary),
        f"contexts={contexts}",
        f"codec={codec}",
        f"load={path}",
        *settings,
    ]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ordinary"
        subprocess.run(cmd + [f"repack={out}"], check=True)
        ordinary = unpack(path, vocab, bytes(range(v))).read()
        assert out.read_bytes() == ordinary
        model = Reference(out, vocab, context=True, outputs=v)
        pairs = [
            ("Mia put the key in the blue box. When she came back,", " the key"),
            ("The book was published near the end of the decade.", " In the"),
        ]
        passages = Path(tmp) / "passages"
        passages.write_text(
            "".join(p.encode().hex() + "\t" + t.encode().hex() + "\n" for p, t in pairs)
        )
        expected = subprocess.check_output(
            cmd + [f"passages={passages}"], text=True
        ).splitlines()
        restored = subprocess.check_output(
            [f"load={out}" if arg.startswith("load=") else arg for arg in cmd]
            + [f"passages={passages}"],
            text=True,
        )
        assert expected == restored.splitlines()
        for (p, t), line in zip(pairs, expected, strict=True):
            tape = []

            def push(code):
                if len(tape) == 32:
                    del tape[:16]
                tape.append(code)

            for code in encode(p):
                push(code)
            nll = 0.0
            for code in encode(t):
                ids = vocab.lookup(tape)[:, -1].view(1, -1).long()
                logp = model(ids)[0, -1].double().log_softmax(-1)
                np.testing.assert_allclose(
                    logp.exp().sum().item(), 1.0, rtol=0, atol=1e-12
                )
                nll -= logp[code].item()
                push(code)
            np.testing.assert_allclose(nll, float(line.split()[0]), rtol=0, atol=1e-8)
    print("Ordinary and compact reloads, normalization and both prefix scores agree")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("codec", "contexts", "checkpoint", "binary"):
        p.add_argument(key, type=Path)
    p.add_argument("settings", nargs="+")
    args = p.parse_args()
    verify(args.codec, args.contexts, args.checkpoint, args.binary, args.settings)
