"""Sample counterfactual name pairs exclusively from training symbols."""

import argparse
from pathlib import Path

import numpy as np
from fit_name_attention import name_table


def prepare(tables, text, out):
    codec = (tables / "pieces.bin").read_bytes()
    vocab, short = codec[4:6]
    names = name_table(codec, text)
    # Use leading-space spellings for both assignments and match symbol count.
    labels = {tuple(c for c in label if c is not None) for label in names.values()}
    by_length = {n: sorted(x for x in labels if len(x) == n) for n in (1, 2)}
    word_id = np.full((vocab, vocab), -1, int)
    single = np.full(vocab, -1, int)
    ordered = sorted(labels)
    for i, key in enumerate(ordered):
        if len(key) == 2:
            word_id[key] = i
        else:
            single[key[0]] = i
    stream = np.memmap(tables / "codes.bin", "u1", "r")
    rng = np.random.default_rng(73048)
    pairs = []
    while len(pairs) < 4096:
        seq = stream[
            rng.integers(0, len(stream) * 9 // 10 - 72, size=2048)[:, None]
            + np.arange(72)
        ]
        identities = np.full(seq.shape, -1)
        phase = np.zeros(len(seq), bool)
        for t, symbol in enumerate(seq.T):
            identities[:, t] = np.where(
                phase, word_id[seq[:, max(t - 1, 0)], symbol], single[symbol]
            )
            phase = (~phase) & (symbol >= short)
        end = 71
        for row in np.flatnonzero(
            (identities[:, end] >= 0)
            & (identities[:, end, None] == identities[:, end - 25 : end - 2]).any(1)
        ):
            label = identities[row, end]
            original = ordered[label]
            candidates = by_length[len(original)]
            foil = candidates[rng.integers(len(candidates))]
            if foil == original or any(
                x == ordered.index(foil) for x in identities[row, end - 32 : end]
            ):
                continue
            changed = seq[row].copy()
            for pos in np.flatnonzero(identities[row] == label):
                changed[pos - len(foil) + 1 : pos + 1] = foil
            t = end
            if (
                len(foil) == 2
                and original[0] != foil[0]
                and (original[1] == foil[1] or rng.random() < 0.5)
            ):
                t -= 1
            if changed[t] == seq[row, t]:
                continue
            pairs.append(
                seq[row, t - 32 : t + 1].tobytes() + changed[t - 32 : t + 1].tobytes()
            )
            if len(pairs) == 4096:
                break
    out.write_bytes(b"".join(pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tables", "text", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.tables, a.text, a.out)
