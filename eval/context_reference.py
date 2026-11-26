"""Independent decoding and scoring of a packed binary context transformer."""

import argparse
import io
import subprocess
from pathlib import Path
import numpy as np

from context_vocab import ContextVocab
from piece_reference import Reference


def unpack(checkpoint, vocab, alphabet, changed=None):
    data = checkpoint.read_bytes()
    if data.startswith(b"BGATES1"):
        return io.BufferedReader(io.BytesIO(data))
    seed = None
    tile_mask = None
    tile_index = 0
    layer_seeds = None
    if data.startswith((b"BSZ1", b"BMX1", b"BLX1")):
        offset = 12
        if data.startswith(b"BLX1"):
            count = int.from_bytes(data[4:8], "little")
            layer_seeds = np.frombuffer(data, "<u8", count, 8)
            offset = 8 + count * 8
            seed = 0
        else:
            seed = int.from_bytes(data[4:12], "little")
        if data.startswith((b"BMX1", b"BLX1")):
            start = offset + 4
            offset = start + int.from_bytes(data[offset:start], "little")
            tile_mask = np.unpackbits(
                np.frombuffer(data[start:offset], np.uint8), bitorder="little"
            )
        data = data[offset:]
    magic = data[:4]
    assert magic in (b"BOZ1", b"BCZ1")
    payload = subprocess.run(
        ["zstd", "-dcq"], input=data[4:], capture_output=True, check=True
    ).stdout
    tag, header, body = payload.split(b"\n", 2)
    d = int(header.split()[0])
    assert body[:8] == bytes(8)
    keys = list(map(int, vocab.keys))
    lookup = dict(zip(keys, range(len(keys))))
    parent = []
    for key in keys:
        while key > 255:
            key &= (1 << (8 * ((key.bit_length() - 1) // 8))) - 1
            if key in lookup:
                break
        parent.append(lookup[key])
    v = len(alphabet)
    n = len(keys)
    if magic == b"BCZ1":
        length = n * d // 8
        rows = np.frombuffer(body[8 : 8 + length], np.uint8).reshape(-1, n).T.copy()
        for row, p in enumerate(parent):
            if p != row:
                rows[row] ^= rows[p]
        tail = body[8 + length :]
    else:
        group = np.frombuffer(body, np.uint8, d, 8)
        symbols = int(body[8 + d])
        assert symbols in (v, v + 1) and group.max() < symbols
        limit = np.bincount(group, minlength=symbols)
        counts = np.frombuffer(body, np.uint8, n, 9 + d)
        shifts = np.frombuffer(body, np.int8, n, 9 + d + n)
        edits = int(counts.sum())
        offset = 9 + d + 2 * n
        sym = np.frombuffer(body, np.uint8, edits, offset)
        delta = np.frombuffer(body, np.int8, edits, offset + edits)
        levels = np.zeros((n, symbols), np.int16)
        at = 0
        for i, p in enumerate(parent):
            base = np.clip(levels[p] + int(shifts[i]), 0, limit)
            k = int(counts[i])
            idx = sym[at : at + k]
            assert len(np.unique(idx)) == k
            base[idx] += delta[at : at + k]
            assert np.all((base >= 0) & (base <= limit))
            levels[i] = base
            at += k
        bits = np.zeros((n, d), bool)
        for j in range(symbols):
            bits[:, group == j] = levels[:, j, None] > np.arange(limit[j])
        rows = np.packbits(bits, axis=1, bitorder="little")
        tail = body[offset + 2 * edits :]
    if seed is not None:
        # Independently regenerate the random binary matrices using vectorized
        # SplitMix64. Serialized order is QKV, attention out, MLP in, MLP out.
        d, l, h, mh, t, rule, hw, dr, ls, wi = map(int, header.split()[:10])
        assert rule == 0 and mh == 1
        tail = bytearray(tail)
        offset = 8 + v * hw * 8 + 4 * v
        index = 0
        assert layer_seeds is None or len(layer_seeds) == l
        for layer in range(l):
            if layer_seeds is not None:
                index = 0
                seed = int(layer_seeds[layer])
            matrices = []
            for height in [3 * d, 2 * d, mh * d, 2 * d]:
                assert tail[offset : offset + 8] == bytes(8)
                offset += 8
                words = np.frombuffer(tail, "<u8", height * wi, offset)
                offset += words.nbytes
                matrices.append(words)
            differences = [0] * len(matrices)
            for i in [1, 3, 0, 2]:
                words = matrices[i]
                z = np.arange(
                    index + 1, index + 1 + len(words), dtype=np.uint64
                ) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed)
                z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
                z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
                random = z ^ (z >> 31)
                if tile_mask is not None:
                    tiles = (len(words) + 2047) // 2048
                    literal = np.repeat(
                        tile_mask[tile_index : tile_index + tiles], 2048
                    )[: len(words)]
                    literal = literal.astype(bool)
                    if changed is not None:
                        differences[i] = int(
                            np.bitwise_count(words[literal] ^ random[literal]).sum()
                        ) + int(np.bitwise_count(words[~literal]).sum())
                    random[literal] = 0
                    tile_index += tiles
                elif changed is not None:
                    differences[i] = int(np.bitwise_count(words).sum())
                words ^= random
                index += len(words)
            if changed is not None:
                changed.append(differences)
            offset += 4 * ((7 + mh) * d + h * (t + 1))
        assert offset == len(tail)
        assert tile_mask is None or 0 <= len(tile_mask) - tile_index < 8
    raw = tag + b"\n" + header + b"\n" + body[:8] + rows.tobytes() + tail
    return io.BufferedReader(io.BytesIO(raw))


def check(checkpoint, dict_path, manifest, count):
    raw = np.frombuffer(Path("input.txt").read_bytes(), np.uint8)
    alphabet, ids = np.unique(raw, return_inverse=True)
    vocab = ContextVocab(dict_path, alphabet.tobytes())
    model = Reference(
        unpack(checkpoint, vocab, alphabet), vocab, context=True, outputs=len(alphabet)
    )
    va = ids[len(ids) * 9 // 10 :]
    starts, expected = np.loadtxt(manifest, max_rows=count, ndmin=2).T
    # Only the current window goes into each context lookup.
    for s, loss in zip(starts.astype(int), expected):
        addresses = vocab.lookup(va[s : s + 32])[:, -1].view(1, -1).long()
        logits = model(addresses)[0].double()
        logp = logits.log_softmax(-1)
        np.testing.assert_allclose(logp.exp().sum(1), 1.0, rtol=0, atol=1e-12)
        actual = -logp[np.arange(32), va[s + 1 : s + 33]].mean().item()
        np.testing.assert_allclose(actual, loss, rtol=0, atol=1e-8)
    return len(expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "vocab", "rows"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=32)
    a = p.parse_args()
    print(f"{check(a.checkpoint,a.vocab,a.rows,a.count)} byte window losses reproduced")
