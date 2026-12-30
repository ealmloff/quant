"""Fit an induction head and binary MLP corrections for repeated symbols."""

import argparse
from pathlib import Path

import numpy as np
from fit_name_attention import Block, ContextVocab, name_table, projections


def code(value, base):
    return [(base + bit, bool(value & (1 << bit))) for bit in range(8)]


def predecessor_tests(stream, vocab_size):
    """Select up to six binary comparisons using ambiguous copies in training text."""
    rng = np.random.default_rng(541209)
    # Each group is one query, with all matching keys in increasing time order.
    # Positions j=0 and j=1 both have symbol zero of the tape as their key.
    queries, keys, ages, correct, lengths = [], [], [], [], []
    for _ in range(6):
        starts = rng.integers(0, len(stream) * 8 // 10 - 33, 4096)
        seq = stream[starts[:, None] + np.arange(33)]
        for t in range(3, 32, 2):
            j = np.arange(t)
            matches = seq[:, np.maximum(j - 1, 0)] == seq[:, t, None]
            useful = (matches.sum(1) >= 2) & (
                matches & (seq[:, :t] == seq[:, t + 1, None])
            ).any(1)
            rows, j = np.where(matches & useful[:, None])
            lengths.append(matches[useful].sum(1))
            queries.append(seq[rows, t - 1])
            keys.append(seq[rows, np.maximum(j - 2, 0)])
            ages.append(j)
            correct.append(seq[rows, j] == seq[rows, t + 1])
    a, b, pos, hit, n = map(np.concatenate, (queries, keys, ages, correct, lengths))
    begin = np.cumsum(n) - n
    score = pos.copy()

    def copies(values):
        best = np.repeat(np.maximum.reduceat(values, begin), n)
        return np.count_nonzero(hit & (values == best))

    candidates = [(1 << bit, 1 << bit) for bit in range(8)]
    candidates.extend((255, symbol) for symbol in range(vocab_size))
    chosen = []
    for _ in range(6):
        old = best = copies(score)
        winner = None
        for mask, value in candidates:
            distance = ((a & mask) == value) != ((b & mask) == value)
            count = copies(score - 32 * distance)
            if count > best:
                best, winner = count, (mask, value)
        if best == old:
            break
        mask, value = winner
        score -= 32 * (((a & mask) == value) != ((b & mask) == value))
        chosen.append(winner)
    return chosen


def evidence(tables, emb, head, bias, candidates, tests):
    v = len(head)
    vocab = ContextVocab(tables / "contexts.bin", bytes(range(v)))
    stream = np.memmap(tables / "codes.bin", "u1", "r")
    logits = (
        (2 * emb.astype(np.float32) - 1) @ (2 * head.astype(np.float32) - 1).T + bias
    ) * (12 / np.sqrt(2048))
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    # Each MLP gate sets a pair of residual bits. Both head columns that
    # belong to j increase its logit relative to the other classes.
    delta = np.zeros((vocab.size, v, 3), np.float32)
    for j, cols in enumerate(candidates):
        for k, pair in enumerate(cols):
            delta[:, j, k:] += (
                (1 - emb[:, 2 * pair])
                * (1 + int(head[j, 2 * pair + 1]))
                * (48 / np.sqrt(2048))
            )[:, None]
    distance = np.zeros((v, v), np.int8)
    for mask, value in tests:
        feature = (np.arange(v) & mask) == value
        distance += feature[:, None] != feature
    rng = np.random.default_rng(722312)
    gain = np.zeros((2, v, v, 4))
    for batch in range(96):
        # The final quarter supplies independent calibration windows.
        cutoff = len(stream) * 8 // 10
        lo, hi = (0, cutoff) if batch < 72 else (cutoff, len(stream) * 9 // 10)
        starts = rng.integers(lo, hi - 33, 2048)
        seq = stream[starts[:, None] + np.arange(33)]
        table = vocab.lookup(seq[:, :32].ravel()).numpy().reshape(-1, 32, 8)
        rows = table[:, np.arange(32), np.arange(32).clip(max=7)]
        last = np.full((len(seq), v), -1, int)
        batch_index = np.arange(len(seq))
        for t in range(1, 32):
            # At p=0 the previous-key mask attends to itself. At p>0
            # the induction head may select only positions strictly before p.
            key = seq[:, max(0, t - 2)]
            last[batch_index, key] = seq[:, t - 1]
            x = seq[:, t]
            following = last[batch_index, x]
            seen = following >= 0
            if tests:
                pos = np.arange(t)
                valid = seq[:, np.maximum(pos - 1, 0)] == x[:, None]
                metric = distance[seq[:, t - 1, None], seq[:, np.maximum(pos - 2, 0)]]
                score = np.where(valid, pos - 32 * metric.astype(int), -1024)
                following = seq[batch_index, score.argmax(1)]
            ids = rows[seen, t]
            q = x[seen]
            j = following[seen]
            truth = seq[seen, t + 1] == j
            d = delta[ids, j]
            gains = truth[:, None] * d - np.log1p(probs[ids, j, None] * np.expm1(d))
            index = q.astype(int) * v + j
            for depth in range(3):
                gain[int(batch >= 72), :, :, depth + 1] += np.bincount(
                    index, weights=gains[:, depth], minlength=v * v
                ).reshape(v, v)
    return gain


def fit_rules(gain):
    tr, cv = gain
    v = tr.shape[0]
    rules = []
    for j in range(v):
        # Choose either a shared depth or a short list of query-specific
        # depths. Charge a fixed cost per conjunction in both fitting folds.
        best = tr[:, j].sum(0).argmax()
        shared = cv[:, j, best].sum() - 4 if best else 0
        depths = tr[:, j].argmax(1)
        ix = np.arange(v)
        useful = (depths > 0) & (tr[ix, j, depths] > 12) & (cv[ix, j, depths] > 4)
        if (cv[ix, j, depths][useful] - 4).sum() > max(shared, 0):
            rules.extend((q, j, int(depths[q])) for q in ix[useful])
        elif shared > 0 and tr[:, j, best].sum() > 12:
            rules.append((None, j, int(best)))
    assert len(rules) <= 1024
    return rules


def fit(args):
    raw = bytearray(args.initial.read_bytes())
    header, groups = projections(raw)
    assert list(map(int, header.split()[:5])) == [2048, 7, 32, 1, 32]
    codec = (args.tables / "pieces.bin").read_bytes()
    assert codec[:4] == b"PCD1"
    v = codec[4]
    vocab = ContextVocab(args.tables / "contexts.bin", bytes(range(v)))
    start = raw.index(b"\n", raw.index(b"\n") + 1) + 9

    def matrix(at, rows):
        return np.unpackbits(
            np.frombuffer(raw, "u1", rows * 256, at).reshape(rows, 256),
            axis=1,
            bitorder="little",
        )

    emb = matrix(start, vocab.size)
    assert np.array_equal(emb[:, ::2], emb[:, 1::2])
    at = start + vocab.size * 256 + 8
    head = matrix(at, v)
    bias = np.frombuffer(raw, "<i4", v, at + v * 256)
    cols = [np.flatnonzero(h[::2])[::-1][:3] for h in head]
    assert all(len(owned) == 3 for owned in cols)
    reserve = np.flatnonzero(head.any(0))[0] // 2 - 24
    assert not emb[:, 2 * reserve : 2 * (reserve + 24)].any()
    mapping = name_table(codec, args.text)
    prefixes = {a for a, _ in mapping.values() if a is not None}
    tail = 2 * len(prefixes) + 10
    assert reserve == tail + 9
    assert len(mapping) + 8 <= 1024
    for group in groups[2:]:
        th = Block(raw, group, 2048).thresholds
        assert all((th[idx : idx + 2048] < -2048).all() for idx in (4 * 2048, 7 * 2048))

    # Move name retrieval after the induction correction. The two inserted
    # blocks originally had all residual write gates closed.
    def bounds(i):
        return slice(groups[i]["q"].start - 8, groups[i + 1]["q"].start - 8)

    raw[bounds(1)], raw[bounds(3)] = raw[bounds(3)], raw[bounds(1)]
    first, lookup, apply = (Block(raw, g, 2048) for g in groups[:3])

    def both(block, name, pair, terms, *, any_match=False, write=False):
        for dest in (2 * pair, 2 * pair + 1):
            block.row(name, dest, terms, any_match)
            if write:
                block.const(name, 2048 + dest, True)

    high = reserve
    prior = reserve + 8
    selected = reserve + 16
    for k in range(8):
        both(first, "ao", prior + k, [(k, True)], write=True)
        both(first, "m1", len(mapping) + k, [(tail + k, True)])
        both(first, "m2", high + k, [(len(mapping) + k, True)], write=True)
    tests = []
    if args.predecessor:
        stream = np.memmap(args.tables / "codes.bin", "u1", "r")
        tests = predecessor_tests(stream, v)
        # The second head reads two positions back. Its query and key are
        # constant, so a positive offset at distance two selects that position.
        first.thresholds[8 * 2048 + 32 + 32 + 2] = 1
        for k in range(8):
            both(first, "v", 32 + k, [(tail + k, True)])
            both(first, "ao", selected + k, [(32 + k, True)], write=True)
    lookup.latest_best_key()
    for lane in range(64):
        lookup.row("q", lane, [(high + lane % 8, True)])
        lookup.row("k", lane, [(prior + lane % 8, True)])
    # Every identity bit has at least seven lanes. The extra comparisons
    # only break ties between exact matches of the current symbol.
    for lane, (mask, value) in enumerate(tests, 64 - len(tests)):
        for name, base in (("q", prior), ("k", selected)):
            terms = [
                (base + bit, bool(value & (1 << bit)))
                for bit in range(8)
                if mask & (1 << bit)
            ]
            lookup.row(name, lane, terms)
    for k in range(8):
        both(lookup, "v", k, [(high + k, True)])
        both(lookup, "v", k + 8, [(prior + k, True)])
    lookup.duplicate("v", 32)
    for k in range(8):
        both(lookup, "ao", prior + k, [(k, True)], write=True)
        both(lookup, "ao", selected + k, [(k + 8, True)], write=True)
        for b in (0, 1):
            both(lookup, "m1", 2 * k + b, [(high + k, bool(b)), (selected + k, not b)])
    lookup.duplicate("m1", 32)
    both(
        lookup,
        "m2",
        selected,
        [(i, True) for i in range(16)],
        any_match=True,
        write=True,
    )
    if args.predecessor:
        print("Predecessor comparisons (mask, value)", tests, flush=True)
    rules = fit_rules(evidence(args.tables, emb, head, bias, cols, tests))
    for i, (q, j, depth) in enumerate(rules):
        terms = code(j, prior) + [(selected, False)]
        if q is not None:
            terms += code(q, high)
        both(apply, "m1", i, terms)
    apply.duplicate("m1", 2 * len(rules))
    # Closing the correction gates yields the identical name-retrieval
    # control. Save it before enabling the learned writes.
    args.disabled.write_bytes(raw)
    for j, columns in enumerate(cols):
        for k, col in enumerate(columns, 1):
            terms = [
                (i, True)
                for i, (_, target, depth) in enumerate(rules)
                if j == target and depth >= k
            ]
            if terms:
                for dest in (2 * col, 2 * col + 1):
                    apply.const("m2", dest, True)
                    apply.row("m2", 2048 + dest, terms, any_match=True)
    args.output.write_bytes(raw)
    if args.warm_output:
        for group in groups[4:]:
            thresholds = Block(raw, group, 2048).thresholds
            for offset in (4 * 2048, 7 * 2048):
                thresholds[offset : offset + 2048] = -158
        args.warm_output.write_bytes(raw)
    print(
        len(rules),
        "MLP rules;",
        sum(q is not None for q, _, _ in rules),
        "query-specific",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("initial", "tables", "text", "disabled", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--warm-output", type=Path)
    parser.add_argument(
        "--predecessor",
        action="store_true",
        help="Fit a tie breaker for repeated keys from training prose",
    )
    fit(parser.parse_args())
