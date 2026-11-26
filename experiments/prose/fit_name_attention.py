"""Fit native binary attention and MLP signs to repeated wordpieces in training prose.

The first block recognizes a complete name from its two symbols. The second
can retrieve that name at a later position. Both export normal BGATES1
checkpoints. Training text, counts and name lists are unnecessary at inference.
"""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np

from restore_body import projections

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
from context_vocab import ContextVocab


def pack(bits):
    return np.packbits(bits, axis=-1, bitorder="little")


def bit_columns(ids):
    return ((ids[:, None] >> np.arange(8)) & 1).astype(bool)


def name_table(codec, text):
    symbols, short = codec[4:6]
    pieces = {}
    pos = 6
    while pos < len(codec):
        length = codec[pos]
        pieces[codec[pos + 1 : pos + 1 + length]] = len(pieces)
        pos += 1 + length

    def codes(i):
        if i < short:
            return (None, i)
        return (short + (i - short) // symbols, (i - short) % symbols)

    counts = Counter()
    # Use only the beginning of the training corpus. Keep a complete line at
    # each boundary so a split phrase cannot invent a training name.
    with text.open("rb") as f:
        limit = text.stat().st_size * 8 // 10
        while f.tell() < limit:
            chunk = f.read(min(2**20, limit - f.tell())) + f.readline()
            counts.update(
                re.findall(rb"\b(?:named|called) ([A-Z][a-z]{1,18})\b", chunk)
            )
    entries = {}
    for word, count in counts.most_common():
        target = pieces.get(b" " + word)
        if count < 2 or target is None:
            continue
        for spelling in [b" " + word, word]:
            if spelling in pieces and len(entries) < 1000:
                entries[codes(pieces[spelling])] = codes(target)
    return entries


class Block:
    """Write threshold functions using only the existing dense binary rows."""

    def __init__(self, ordinary, group, width):
        self.width = width
        self.weights = {
            key: np.frombuffer(ordinary, "u1", sl.stop - sl.start, sl.start).reshape(
                -1, width // 8
            )
            for key, sl in group.items()
        }
        self.thresholds = np.frombuffer(
            ordinary, "<i4", 8 * width + 32 * 33, group["m2"].stop
        )
        self.starts = dict(
            q=0, k=width, v=2 * width, ao=3 * width, m1=5 * width, m2=6 * width
        )

    def const(self, name, dest, value):
        self.thresholds[self.starts[name] + dest] = (
            self.width + 1 if value else -self.width - 1
        )

    def row(self, name, dest, terms, any_match=False):
        # Every input feature occupies two equal signs. Opposite weights
        # cancel that feature exactly. Matching weights contribute +/-2.
        weights = np.tile([True, False], self.width // 2)
        for pair, positive in terms:
            weights[2 * pair : 2 * pair + 2] = positive
        self.weights[name][dest] = pack(weights)
        self.thresholds[self.starts[name] + dest] = (
            (2 * len(terms) - 3) if any_match else (1 - 2 * len(terms))
        )

    def duplicate(self, name, start):
        w = self.weights[name]
        w[start + 1 :: 2] = w[start::2]
        t = self.thresholds[self.starts[name] : self.starts[name] + len(w)]
        t[start + 1 :: 2] = t[start::2]

    def latest_best_key(self):
        self.thresholds[8 * self.width : 8 * self.width + 32] = 65
        self.thresholds[8 * self.width + 32 :] = 0


def train(args):
    work = args.tables
    codec = (work / "pieces.bin").read_bytes()
    assert codec[:4] == b"PCD1"
    vocab_size, short = codec[4:6]
    mapping = name_table(codec, args.text)
    keys, labels = list(mapping), list(mapping.values())
    prefixes = sorted({a for a, _ in labels if a is not None})
    assert len(prefixes) <= 32 and mapping
    vocab = ContextVocab(work / "contexts.bin", bytes(range(vocab_size)))
    n, d = vocab.size, 2048
    ordinary = bytearray(args.template.read_bytes())
    header, groups = projections(ordinary)
    assert list(map(int, header.split()[:5])) == [d, 7, 32, 1, 32]
    blocks = [Block(ordinary, g, d) for g in groups]
    stream = np.memmap(work / "codes.bin", "u1", "r")
    rng = np.random.default_rng(784301)

    def sample(count):
        starts = rng.integers(0, len(stream) * 9 // 10 - 33, size=count)
        return stream[starts[:, None] + np.arange(33)].astype(int)

    target_file = work / "targets.bin"
    with target_file.open("rb") as f:
        assert f.read(20) == b"TGT1" + vocab.signature.to_bytes(
            8, "little"
        ) + n.to_bytes(4, "little") + vocab_size.to_bytes(4, "little")
    target = np.memmap(target_file, "<f4", "r", offset=20, shape=(n, vocab_size))
    # Estimate from corpus windows how often a known name begins after a
    # context row. Interpolate with the shorter context for infrequent rows.
    double = np.zeros((vocab_size, vocab_size), bool)
    single = np.zeros(vocab_size, bool)
    for p, u in keys:
        if p is None:
            single[u] = True
        else:
            double[p, u] = True
    seq = sample(48000)
    contexts = vocab.lookup(seq[:, :32].ravel()).numpy().reshape(-1, 32, 8)
    rows = contexts[:, np.arange(31), np.minimum(7, np.arange(31))]
    starts_name = single[seq[:, 1:32]] | double[seq[:, 1:32], seq[:, 2:33]]
    exposures = np.bincount(rows.ravel(), minlength=n)
    hits = np.bincount(rows[starts_name], minlength=n)
    parent_ids = {int(key): i for i, key in enumerate(vocab.keys)}
    rate = np.empty(n)
    for idx, key in enumerate(map(int, vocab.keys)):
        parent = key
        while parent > 255:
            parent &= (1 << (8 * ((parent.bit_length() - 1) // 8))) - 1
            if parent in parent_ids:
                break
        back = rate[parent_ids[parent]] if parent != key else starts_name.mean()
        rate[idx] = (hits[idx] + 32 * back) / (exposures[idx] + 32)
    # Paired input features preserve the unary head's logit resolution. One
    # pair in each output group has a single positive head weight, the others
    # have two. Their sums attain every integer from zero to 2*count-1.
    m = len(prefixes)
    present, two, first, tail = 2 * m, 2 * m + 1, 2 * m + 2, 2 * m + 10
    confidence = tail + 8
    feature_count = confidence + 1 + args.reserve_pairs
    current = (vocab.keys % 256).astype(int) - 1
    embedding = np.zeros((n, d // 2), bool)
    embedding[:, :m] = current[:, None] == prefixes
    embedding[:, tail : tail + 8] = bit_columns(current)
    embedding[:, confidence] = rate >= args.name_rate
    prior = np.bincount(seq.ravel(), minlength=vocab_size) + 1
    prior = prior / prior.sum()
    counts = np.ones(vocab_size, int)
    for _ in range(d // 2 - feature_count - vocab_size):
        counts[np.argmax(prior**0.2 / (counts + 0.5))] += 1
    lanes = 2 * counts - 1
    scale = 12 / np.sqrt(d)
    bias = np.rint(np.log(prior) / scale).astype("<i4")
    levels = np.empty((n, vocab_size), np.uint8)
    for start in range(0, n, 512):
        sl = slice(start, start + 512)
        q = target[sl]
        delta = (np.log(q) - bias * scale) / (4 * scale) + lanes / 2
        best = np.full(len(q), np.inf)
        for shift in np.arange(-4.0, 4.1, 0.25):
            z = np.rint(delta + shift).clip(0, lanes)
            logits = (z - lanes / 2) * (4 * scale) + bias * scale
            loss = np.log(np.exp(logits).sum(1)) - (logits * q).sum(1)
            better = loss < best
            levels[sl][better] = z[better]
            best[better] = loss[better]
    read = np.zeros((vocab_size, d), bool)
    pos = feature_count
    for j, count in enumerate(counts):
        cols = np.arange(pos, pos + count)
        pos += count
        embedding[:, cols[0]] = levels[:, j] % 2 != 0
        embedding[:, cols[1:]] = levels[:, j, None] // 2 >= np.arange(1, count)
        read[j, 2 * cols] = True
        read[j, 2 * cols[1:] + 1] = True
    offset = ordinary.index(b"\n", ordinary.index(b"\n") + 1) + 9
    emb = pack(np.repeat(embedding, 2, axis=1)).tobytes()
    ordinary[offset : offset + len(emb)] = emb
    offset += len(emb) + 8
    head = pack(read).tobytes()
    ordinary[offset : offset + len(head)] = head
    ordinary[offset + len(head) : offset + len(head) + bias.nbytes] = bias.tobytes()
    for b in blocks:
        b.thresholds[4 * d : 5 * d] = -d - 1
        b.thresholds[7 * d : 8 * d] = -d - 1
    args.control.write_bytes(ordinary)

    recognize, retrieve = blocks[:2]
    recognize.latest_best_key()
    for k in range(2 * d):
        recognize.const("q" if k < d else "k", k % d, True)
    for bit in range(8):
        for row in (2 * bit, 2 * bit + 1):
            recognize.row("v", row, [(tail + bit, True)])
        for dest in (2 * (first + bit), 2 * (first + bit) + 1):
            recognize.row("ao", dest, [(bit, True)])
            recognize.const("ao", d + dest, True)
    recognize.duplicate("v", 16)
    for idx, (prefix, suffix) in enumerate(keys):
        terms = [(tail + i, bool(suffix & (1 << i))) for i in range(8)]
        if prefix is not None:
            terms += [(first + i, bool(prefix & (1 << i))) for i in range(8)]
        for k in (2 * idx, 2 * idx + 1):
            recognize.row("m1", k, terms)
    recognize.duplicate("m1", 2 * len(keys))
    labels_first = np.array([u if p is None else p for p, u in labels])
    labels_tail = np.array([u for p, u in labels])
    is_two = np.array([p is not None for p, u in labels])
    output_bits = np.column_stack(
        [
            is_two[:, None] & (labels_first[:, None] == prefixes),
            np.ones(len(keys), bool),
            is_two,
            bit_columns(labels_first),
            bit_columns(labels_tail),
        ]
    )
    for idx, column in enumerate(output_bits.T):
        for dest in (2 * (m + idx), 2 * (m + idx) + 1):
            recognize.row("m2", dest, [(i, True) for i in np.flatnonzero(column)], True)
            recognize.const("m2", d + dest, True)

    retrieve.latest_best_key()
    # Each bank of eight heads carries 256 duplicated one-hot value bits.
    # Bank 0 recalls a first symbol, bank 1 a suffix after a matching prefix,
    # and bank 2 a first symbol when the query context favors names.
    for head_id in range(24):
        bank, shard = divmod(head_id, 8)
        for k in range(64):
            row = head_id * 64 + k
            if bank == 1:
                retrieve.row("q", row, [(k % m, True)])
                retrieve.row("k", row, [(m + k % m, True)])
            else:
                retrieve.row("q", row, [(confidence, True)] if bank == 2 else [])
                retrieve.row("k", row, [(present, True)])
            j = shard * 32 + k // 2
            source = tail if bank == 1 else first
            terms = [(two if bank == 1 else present, True)] + [
                (source + i, bool(j & (1 << i))) for i in range(8)
            ]
            retrieve.row("v", row, terms)
    retrieve.duplicate("v", 24 * 64)
    for j in np.unique(np.r_[labels_first, labels_tail]):
        for index, dest in enumerate(np.flatnonzero(read[j])[::-1]):
            terms = [
                (offset + j, True)
                for offset, depth in [
                    (0, args.weak),
                    (256, args.suffix),
                    (512, args.strong),
                ]
                if index < depth
            ]
            if terms:
                retrieve.row("ao", d + dest, terms, True)
                retrieve.const("ao", dest, True)
    args.output.write_bytes(ordinary)
    if args.warm_output:
        for block in blocks[2:]:
            for start in (4 * d, 7 * d):
                block.thresholds[start : start + d] = -158
        args.warm_output.write_bytes(ordinary)
    print(
        f"{len(keys)} spellings fitted from training text, {len(set(labels))} distinct output names"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("template", "tables", "text", "control", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--name-rate", type=float, default=0.035)
    parser.add_argument("--weak", type=int, default=1)
    parser.add_argument("--strong", type=int, default=5)
    parser.add_argument("--suffix", type=int, default=4)
    parser.add_argument("--reserve-pairs", type=int, default=0)
    parser.add_argument(
        "--warm-output",
        type=Path,
        help="Also export a trainable initialization for the five later blocks",
    )
    train(parser.parse_args())
