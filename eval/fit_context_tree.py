"""Fit a suffix-closed transformer input vocabulary using only training text."""

import argparse
import struct
from pathlib import Path

import numpy as np


def select(parents, scores, budget):
    def keep(cost):
        gains = [s.copy() - cost for s in scores]
        for depth in reversed(range(1, len(scores))):
            np.add.at(gains[depth - 1], parents[depth], gains[depth].clip(min=0))
        chosen = [np.ones(len(scores[0]), dtype=bool)]
        for parent, gain in zip(parents[1:], gains[1:]):
            chosen.append((gain > 0) & chosen[-1][parent])
        return np.concatenate(chosen)

    low, high = 0.0, 500.0
    for _ in range(19):
        mid = (low + high) / 2
        if keep(mid).sum() > budget:
            low = mid
        else:
            high = mid
    return np.flatnonzero(keep(high))


def fit(text, budget, output, folds=False):
    alphabet, ids = np.unique(np.frombuffer(text, np.uint8), return_inverse=True)
    v = len(alphabet)
    prior = (np.bincount(ids) + 1) / (len(ids) + v)
    keys = np.zeros(len(ids) - 1, np.uint64)
    previous_keys = np.array([0], np.uint64)
    previous = np.broadcast_to(prior, (3, 1, v)).astype("f")
    words, parents, scores, targets = [], [], [], []
    fold_targets = [[], []]
    for depth in range(8):
        keys[depth:] |= (ids[: len(keys) - depth].astype(np.uint64) + 1) << (8 * depth)
        unique, ix, freq = np.unique(
            keys[depth:], return_inverse=True, return_counts=True
        )
        keep = freq >= (1 if depth == 0 else 2)
        ok = keep[ix]
        ix = (np.cumsum(keep) - 1)[ix[ok]]
        unique = unique[keep]
        fold = ((np.arange(depth, len(keys)) // 512) % 2)[ok]
        target = ids[depth + 1 :][ok]
        counts = np.bincount(
            (fold * len(unique) + ix) * v + target, minlength=2 * len(unique) * v
        )
        counts = counts.reshape(2, len(unique), v).astype("f")
        pooled = np.concatenate((counts, counts.sum(0, keepdims=True)))
        parent = np.searchsorted(
            previous_keys, unique & np.uint64((1 << (8 * depth)) - 1)
        )
        back = previous[:, parent, :]
        total = pooled.sum(2, keepdims=True)
        seen = np.count_nonzero(pooled, 2)[:, :, None].astype("f")
        unseen = back * (pooled == 0)
        unseen /= unseen.sum(2, keepdims=True).clip(min=1e-10)
        prob = (pooled + 0.64 * seen * unseen) / (total + 0.64 * seen).clip(min=1e-10)
        prob = 0.88 * prob + 0.12 * ((pooled + (seen + 1) * back) / (total + seen + 1))
        prob = np.where(total != 0, prob, back) * 0.999 + prior.astype("f") * 0.001
        prob /= prob.sum(2, keepdims=True)
        gain = np.log(prob) - np.log(back.clip(min=1e-10))
        cross = (counts[1] * gain[0] + counts[0] * gain[1]).sum(1)
        train = (pooled[2] * gain[2]).sum(1) - 1.1 * seen[2, :, 0]
        scores.append(0.65 * cross + 0.35 * train)
        words.append(unique)
        parents.append(parent)
        targets.append(prob[2])
        if folds:
            for i in range(2):
                fold_targets[i].append(prob[1 - i])
        previous_keys, previous = unique, prob

    selected = select(parents, scores, budget)
    keys = np.concatenate(words)
    records = sorted(
        (int(keys[i]).to_bytes(8, "little").rstrip(b"\0"), i) for i in selected[v:]
    )
    vocab = bytearray(b"CTX1" + bytes([v]) + alphabet.tobytes())
    last = b""
    for word, _ in records:
        prefix = next(
            (i for i, (a, b) in enumerate(zip(last, word)) if a != b),
            min(len(last), len(word)),
        )
        vocab.append(16 * prefix + len(word) - prefix)
        vocab.extend(word[prefix:])
        last = word
    signature = 0xCBF29CE484222325
    for byte in vocab:
        signature = ((signature ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    ids = np.r_[np.arange(v), [i for _, i in records]]
    output.mkdir(exist_ok=True, parents=True)
    (output / f"ctx{budget}.bin").write_bytes(vocab)
    header = struct.pack("<4sQII", b"TGT1", signature, len(selected), v)
    (output / f"targets{budget}.bin").write_bytes(
        header + np.concatenate(targets)[ids].astype("<f4").tobytes()
    )

    if folds:
        for i, rows in enumerate(fold_targets):
            (output / f"held{i}-{budget}.bin").write_bytes(
                header + np.concatenate(rows)[ids].astype("<f4").tobytes()
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("budget", type=int)
    parser.add_argument("--folds", action="store_true")
    args = parser.parse_args()
    text = Path("input.txt").read_bytes()
    fit(text[: len(text) * 9 // 10], args.budget, args.output, args.folds)
