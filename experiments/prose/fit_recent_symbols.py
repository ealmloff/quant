"""Fit causal binary attention writes for symbols repeated in nearby prose."""

import argparse
from pathlib import Path

import numpy as np

from fit_induction import code
from fit_name_attention import Block, ContextVocab, projections


def fit(args):
    raw = bytearray(args.initial.read_bytes())
    header, groups = projections(raw)
    assert list(map(int, header.split()[:5])) == [2048, 7, 32, 1, 32]
    width, heads = 2048, 32
    size = (args.tables / "pieces.bin").read_bytes()[4]
    vocab = ContextVocab(args.tables / "contexts.bin", bytes(range(size)))
    at = raw.index(b"\n", raw.index(b"\n") + 1) + 9

    def bits(at, rows):
        data = np.frombuffer(raw, "u1", rows * 256, at).reshape(rows, 256)
        return np.unpackbits(data, axis=1, bitorder="little")

    embedding = bits(at, vocab.size)
    at += vocab.size * 256 + 8
    head = bits(at, size)
    bias = np.frombuffer(raw, "<i4", size, at + size * 256)
    scale = 12 / np.sqrt(width)
    # Paired unary columns in the induction initialization. Setting one pair
    # changes the target logit relative to every other class by 4s or 8s.
    assert np.array_equal(embedding[:, ::2], embedding[:, 1::2])
    columns = [np.flatnonzero(row[::2]) for row in head]
    identity = min(col[0] for col in columns) - 24
    assert all(len(col) > 0 for col in columns)
    x = embedding[:, ::2]
    levels = x @ (head[:, ::2].astype(float) + head[:, 1::2]).T
    logits = (4 * levels - 2 * head.sum(1).astype(float) + bias) * scale
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    stream = np.memmap(args.tables / "codes.bin", "u1", "r")
    rng = np.random.default_rng(780610)
    # Each head retrieves the latest symbol belonging to its bucket. Spread
    # frequent symbols across heads so they do not evict one another.
    freq = np.bincount(stream[: len(stream) * 8 // 10 : 17], minlength=size)
    buckets = [np.argsort(-freq, kind="stable")[i::heads] for i in range(heads)]
    owners = np.zeros(size, dtype=int)
    for h, members in enumerate(buckets):
        owners[members] = h
    # Score each possible forced value on the baseline categorical likelihood.
    # The separate calibration fold must prefer the same write to leaving
    # the residual unchanged. Both folds contain training text only.
    gains = [np.zeros((2, len(cols), 2)) for cols in columns]
    for fold, (lo, hi) in enumerate(((0, 8), (8, 9))):
        for _ in range(56 if fold == 0 else 20):
            starts = rng.integers(
                len(stream) * lo // 10, len(stream) * hi // 10 - 33, 1024
            )
            seq = stream[starts[:, None] + np.arange(33)]
            table = vocab.lookup(seq[:, :32].ravel()).numpy().reshape(-1, 32, 8)
            seen = np.full((len(seq), heads), -1, dtype=int)
            index = np.arange(len(seq))
            # The first position can attend to itself. At later positions
            # previous-only attention excludes the current symbol.
            seen[index, owners[seq[:, 0]]] = seq[:, 0]
            for t in range(32):
                if t % 4 == 3:
                    row, h = np.where(seen >= 0)
                    picked = seen[row, h]
                    order = np.argsort(picked, kind="stable")
                    cuts = np.bincount(picked, minlength=size).cumsum()[:-1]
                    for j, selected in enumerate(np.split(row[order], cuts)):
                        ids = table[selected, t, min(t, 7)]
                        cols = columns[j]
                        active = x[ids[:, None], cols]
                        p = prob[ids, j, None]
                        hit = seq[selected, t + 1, None] == j
                        step = 4 * scale * (1 + head[j, 2 * cols + 1])
                        for value in (0, 1):
                            delta = step if value else -step
                            gain = hit * delta - np.log1p(p * np.expm1(delta))
                            gains[j][fold, :, value] += ((active != value) * gain).sum(
                                0
                            )
                seen[index, owners[seq[:, t]]] = seq[:, t]

    block = Block(raw, groups[2], width)
    assert (block.thresholds[4 * width : 5 * width] < -width).all()
    block.latest_best_key()
    writes = 0
    for h, members in enumerate(buckets):
        start = 64 * h
        for lane in range(64):
            dest = start + lane
            block.const("q", dest, True)
            if lane < len(members):
                block.row("k", dest, code(int(members[lane]), identity))
            else:
                block.const("k", dest, False)
            if lane // 2 < len(members):
                block.row("v", dest, code(int(members[lane // 2]), identity))
            else:
                block.const("v", dest, False)
        for lane, j in enumerate(members):
            tr, cv = gains[j]
            k, value = np.unravel_index(tr.argmax(), tr.shape)
            if tr[k, value] <= 12 or cv[k, value] <= 4:
                continue
            for dest in (2 * columns[j][k], 2 * columns[j][k] + 1):
                block.const("ao", dest, bool(value))
                block.row("ao", width + dest, [(start // 2 + lane, True)])
            writes += 1
    args.output.write_bytes(raw)
    print(f"{writes} calibrated symbol writes in {heads} native attention heads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("initial", "tables", "output"):
        parser.add_argument(arg, type=Path)
    fit(parser.parse_args())
