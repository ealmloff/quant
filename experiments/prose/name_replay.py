"""Choose causal training windows that end with a repeated name symbol."""

import argparse
from pathlib import Path

import numpy as np
from fit_name_attention import name_table


def prepare(tables, text, out):
    codec = (tables / "pieces.bin").read_bytes()
    mapping = name_table(codec, text)
    vocab, short = codec[4:6]

    # Extended codes disambiguate complete one- and two-symbol pieces.
    def index(pair):
        a, b = pair
        return b if a is None else short + (a - short) * vocab + b

    lookup = np.full(short + (vocab - short) * vocab, -1)
    for key, label in mapping.items():
        lookup[index(key)] = index(label)
    stream = np.memmap(tables / "codes.bin", "u1", "r")
    rng = np.random.default_rng(73125402)
    with out.open("wb") as f:
        for _ in range(48):
            seq = stream[
                rng.integers(0, len(stream) * 9 // 10 - 72, size=4096)[:, None]
                + np.arange(72)
            ]
            names = np.full(seq.shape, -1)
            phase = np.zeros(len(seq), bool)
            for t, u in enumerate(seq.T.astype(int)):
                name = np.where(
                    phase,
                    short + (seq[:, max(0, t - 1)].astype(int) - short) * vocab + u,
                    np.where(u < short, u, -1),
                )
                names[:, t] = np.where(name >= 0, lookup[name.clip(min=0)], -1)
                phase = (~phase) & (u >= short)
            for t in (36, 54, 71):
                repeat = (names[:, t, None] == names[:, t - 25 : t - 2]).any(1) & (
                    names[:, t] >= 0
                )
                for row in np.flatnonzero(repeat):
                    end = t - int(names[row, t] >= short and rng.random() < 0.5)
                    f.write(seq[row, end - 32 : end + 1].tobytes())
    assert out.stat().st_size >= 33


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tables", "text", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.tables, a.text, a.out)
