"""Fit byte-embedding targets from context counts and distinct left contexts.

Use the two alternating training folds to fit interpolation weights. The
result is a training target table for the existing binary / E2M1 heads.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
from context_vocab import ContextVocab


def candidates(count, distinct, back, kn_back):
    """Each returned row is a normalized next-byte distribution."""
    for counts, b in [(count, back), (distinct, kn_back), (count, kn_back)]:
        n = counts.sum(1, keepdims=True)
        seen = (counts > 0).sum(1, keepdims=True)
        for discount in [0.4, 0.75, 0.92]:
            p = (counts - discount).clip(min=0) + discount * seen * b
            yield np.where(n == 0, b, p / n.clip(min=1))
        for scale in [0.5, 2.0, 6.0]:
            concentration = 0.3 + scale * seen
            yield (counts + concentration * b) / (n + concentration)
    yield back


def kn(count, back):
    seen = (count > 0).sum(1, keepdims=True)
    n = count.sum(1, keepdims=True)
    p = (count - 0.75).clip(min=0) + 0.75 * seen * back
    return np.where(n == 0, back, p / n.clip(min=1))


def fit(text, dictionary, root):
    alphabet, ids = np.unique(np.frombuffer(text, np.uint8), return_inverse=True)
    vocab = ContextVocab(dictionary, alphabet.tobytes())
    depths = np.array([(int(k).bit_length() + 7) // 8 for k in vocab.keys])
    lookup = dict(zip(map(int, vocab.keys), range(vocab.size)))
    parents = np.array(
        [
            lookup[int(k) & ((1 << (8 * max(1, d - 1))) - 1)]
            for k, d in zip(vocab.keys, depths)
        ]
    )
    v, n = len(alphabet), vocab.size
    address = vocab.lookup(ids[:-1]).numpy()
    pos = np.arange(len(address))
    # Reset input history every 32 bytes, matching evaluation windows.
    select = address[pos, np.minimum(7, pos % 32)]
    y = ids[1:]
    fold = pos // 512 % 2
    prior = (np.bincount(y) + 1) / (len(y) + v)
    tables = [np.broadcast_to(prior, (n, v)).copy() for _ in range(3)]
    backs = [t.copy() for t in tables]
    for depth in range(1, 9):
        rows = np.flatnonzero(depths == depth)
        m = len(rows)
        if not m:
            continue
        idx = np.zeros(n, int)
        idx[rows] = np.arange(m)
        addr = address[:, depth - 1]
        ok = depths[addr] == depth
        c = (idx[addr] * v + y)[ok]
        left = ids[(pos[ok] - depth).clip(min=0)]
        counts, distinct, observed = [], [], []
        for f in [0, 1, 2]:
            use = (fold[ok] == f) if f < 2 else np.ones(len(c), bool)
            counts.append(np.bincount(c[use], minlength=m * v).reshape(m, v))
            types = np.unique(c[use] * v + left[use]) // v
            distinct.append(np.bincount(types, minlength=m * v).reshape(m, v))
            use = (depths[select] == depth) & ((fold == f) if f < 2 else True)
            observed.append(
                np.bincount(idx[select[use]] * v + y[use], minlength=m * v).reshape(
                    m, v
                )
            )
        groups = [
            np.floor(np.log2(c.sum(1).clip(min=1))).astype(int).clip(max=12) // 2
            for c in counts
        ]
        datasets = [[] for _ in range(7)]
        for f in (0, 1):
            i, j = observed[1 - f].nonzero()
            X = np.stack(
                [
                    p[i, j]
                    for p in candidates(
                        counts[f],
                        distinct[f],
                        tables[f][parents[rows]],
                        backs[f][parents[rows]],
                    )
                ],
                axis=1,
            )
            for g, ds in enumerate(datasets):
                use = groups[f][i] == g
                ds.append((X[use], observed[1 - f][i[use], j[use]]))
        weights = []
        for ds in datasets:
            X, freq = [np.concatenate(cols) for cols in zip(*ds)]
            w = np.ones(X.shape[1]) / X.shape[1]
            for _ in range(70):
                # Regularize sparse frequency bins with a symmetric prior.
                w = w * ((freq / (X @ w).clip(min=1e-30)) @ X) + 1
                w /= w.sum()
            weights.append(w)
        weights = np.array(weights)
        for f in range(3):
            back = tables[f][parents[rows]]
            kb = backs[f][parents[rows]]
            mix = np.zeros_like(back)
            for k, p in enumerate(candidates(counts[f], distinct[f], back, kb)):
                mix += weights[groups[f], k, None] * p
            tables[f][rows] = mix * 0.9999 + 0.0001 * prior
            backs[f][rows] = kn(distinct[f], kb)
    for name, t in zip(["held1", "held0", "targets"], tables):
        assert np.allclose(t.sum(1), 1) and (t > 0).all()
        (root / f"{name}.bin").write_bytes(
            struct.pack("<4sQII", b"TGT1", vocab.signature, n, v)
            + t.astype("<f4").tobytes()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dictionary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = Path("input.txt").read_bytes()
    args.output.mkdir(parents=True, exist_ok=True)
    fit(text[: len(text) * 9 // 10], args.dictionary, args.output)
