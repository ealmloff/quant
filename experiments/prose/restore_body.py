"""Restore selected binary projection matrices while preserving learned thresholds and readout."""

import argparse
import ast
import re
from pathlib import Path


def projections(data):
    tag, header, _ = data.split(b"\n", 2)
    assert tag == b"BGATES1"
    d, layers, heads, mh, t, rule, hw, dr, _, wi = map(int, header.split()[:10])
    assert rule == dr == 0 and wi * 64 == d
    rows = int(re.search(rb"vocabulary: (\d+)", header)[1])
    p = len(tag) + len(header) + 2

    def matrix(n):
        nonlocal p
        assert data[p : p + 8] == bytes(8)
        part = slice(p + 8, p + 8 + n)
        p = part.stop
        return part

    matrix(rows * wi * 8)
    signature = bytes(
        ast.literal_eval(header.split(b"} ")[-1].split(b" best-key")[0].decode())
    )
    if signature.startswith(b"WPC1"):
        vocab = rows
    else:
        # The output alphabet precedes the context dictionary signature.
        vocab = signature.index(b"CTX1")
    matrix(vocab * hw * 8)
    p += 4 * vocab
    groups = []
    for _ in range(layers):
        q = matrix(3 * d * wi * 8)
        size = d * wi * 8
        groups.append(
            {
                name: slice(q.start + i * size, q.start + (i + 1) * size)
                for i, name in enumerate(("q", "k", "v"))
            }
        )
        for name, n in [("ao", 2 * size), ("m1", mh * size), ("m2", 2 * mh * size)]:
            groups[-1][name] = matrix(n)
        p += 4 * ((7 + mh) * d + heads * (t + 1))
    assert p == len(data)
    return header, groups


def restore(learned, frozen, output, names):
    learned = bytearray(learned.read_bytes())
    frozen = frozen.read_bytes()
    header, groups = projections(learned)
    assert header == projections(frozen)[0]
    for group in groups:
        for name in names:
            s = group[name]
            learned[s] = frozen[s]
    output.write_bytes(learned)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("learned", "frozen", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="+", choices=("q", "k", "v", "ao", "m1", "m2"))
    a = p.parse_args()
    restore(a.learned, a.frozen, a.output, a.names)
