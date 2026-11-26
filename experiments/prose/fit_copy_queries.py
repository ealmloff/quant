"""Fit the two name-retrieval query banks to causal copy gains on training text.

Evaluate the categorical likelihood change when the retrieved symbol receives
a weak or strong boost. Learn threshold functions on the native paired binary
residual features to decide which banks read from the earlier name.
"""

import argparse
from pathlib import Path

import numpy as np

from fit_name_attention import Block, ContextVocab, name_table, pack, projections


def statistics(args, vocab, codec, embedding, read, bias):
    symbols = codec[4]
    mapping = name_table(codec, args.text)
    first = np.full((symbols, symbols), -1, dtype=int)
    for (prev, cur), (prefix, tail) in mapping.items():
        if prev is None:
            first[:, cur] = tail if prefix is None else prefix
    for (prev, cur), (prefix, tail) in mapping.items():
        if prev is not None:
            first[prev, cur] = tail if prefix is None else prefix
    scale = 12 / np.sqrt(2048)
    logits = np.empty((vocab.size, symbols), dtype=np.float32)
    boost = np.zeros((2, vocab.size, symbols), dtype=np.float32)
    for j, bits in enumerate(read):
        cols = np.flatnonzero(bits)[::-1]
        logits[:, j] = (
            4 * embedding[:, cols].sum(axis=1, dtype=int) - 2 * len(cols) + bias[j]
        ) * scale
        for i, depth in enumerate((1, 5)):
            boost[i, :, j] = (1 - embedding[:, cols[:depth]]).sum(axis=1) * 4 * scale
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    codes = np.memmap(args.tables / "codes.bin", "u1", "r")
    rng = np.random.default_rng(374965)
    result = []
    for batches in (96, 32):
        gain = np.zeros((2, vocab.size))
        positive = np.zeros(vocab.size)
        for _ in range(batches):
            starts = rng.integers(0, len(codes) * 9 // 10 - 33, size=1024)
            seq = codes[starts[:, None] + np.arange(33)]
            rows = vocab.lookup(seq[:, :32].ravel()).numpy().reshape(-1, 32, 8)
            rows = rows[:, np.arange(32), np.minimum(7, np.arange(32))]
            prior = np.full(len(seq), -1)
            for t in range(1, 32):
                if t >= 2:
                    last = first[seq[:, t - 2], seq[:, t - 1]]
                    prior = np.where(last >= 0, last, prior)
                # Keep ordinary piece boundaries. At escape prefixes the
                # separate suffix head handles the continuation of the name.
                mask = (prior >= 0) & (seq[:, t] < codec[5])
                row = rows[mask, t]
                cand = prior[mask]
                y = seq[mask, t + 1] == cand
                positive += np.bincount(row, weights=y, minlength=vocab.size)
                for i in (0, 1):
                    delta = boost[i, row, cand]
                    improvement = y * delta - np.log1p(
                        probs[row, cand] * np.expm1(delta)
                    )
                    gain[i] += np.bincount(
                        row, weights=improvement, minlength=vocab.size
                    )
        result.append((gain, positive))
    return result, len(mapping)


def query(features, old, train_gain, check_gain, check_positive):
    # Weighted logistic fit to the signed gain from copying. The compact
    # projection below uses only +/-1 signs or exactly cancelling pairs.
    x = features.astype(np.float32) * 2 - 1
    weight = np.abs(train_gain)
    label = train_gain > 0
    pos = np.maximum(0, train_gain).sum()
    neg = np.maximum(0, -train_gain).sum()
    weight = weight / np.where(label, pos, neg).clip(min=1)
    weight = weight.astype(np.float32)
    coef = np.zeros(x.shape[1], np.float32)
    bias = 0.0
    for _ in range(64):
        pred = 1 / (1 + np.exp(-(x @ coef + bias).clip(-20, 20)))
        grad = (pred - label) * weight
        coef -= 0.12 * (x.T @ grad + 0.02 * coef)
        bias -= 0.12 * grad.sum()
    rank = np.argsort(-np.abs(coef), kind="stable")
    best = (check_gain @ old, None)
    for length in (2, 4, 8, 16, 32, 64, 96, 128, 192, 256):
        cols = rank[:length]
        signs = coef[cols] >= 0
        scores = np.sum(features[:, cols] == signs, axis=1)
        gain = np.bincount(scores, weights=check_gain, minlength=length + 1)[
            ::-1
        ].cumsum()[::-1]
        # Retain most successful copy opportunities on which the initial
        # query was active. Use an independent sample from the training text
        # for choosing the final integer threshold and number of features.
        keep = np.bincount(scores, weights=check_positive * old, minlength=length + 1)[
            ::-1
        ].cumsum()[::-1]
        for cut in range(length + 1):
            if keep[cut] >= 0.97 * keep[0] and gain[cut] > best[0]:
                best = (gain[cut], (cols, signs, cut))
    print(
        "calibration gain",
        round(float(check_gain @ old), 1),
        round(float(best[0]), 1),
        flush=True,
    )
    return best[1]


def fit_hidden(features, cols, original, train, check, pt, pc):
    """Learn conjunctions of input signs. Each leaf takes one MLP neuron pair."""
    work = features.astype(np.float32)
    keep = original.astype(bool)
    gains, validation = train[1] - train[0], check[1] - check[0]
    best = validation @ keep
    rules = None
    for penalty in (0.0, 1.0, 4.0, 16.0):
        # Weighted squared-error reduction, using signed NLL advantage as
        # the response. A retained true repeat increases the copy reward.
        truth = (gains + penalty * pt * keep).astype(np.float32)
        mass = (np.abs(gains) + penalty * pt * keep + 0.05).astype(np.float32)
        leaves = [(np.arange(len(keep)), [])]
        for _ in range(7):
            expanded = []
            for ids, path in leaves:
                if len(ids) < 16:
                    expanded.append((ids, path))
                    continue
                x = work[ids]
                sums = x.T @ truth[ids]
                weights = x.T @ mass[ids]
                other = mass[ids].sum() - weights
                improvement = sums**2 / weights.clip(min=0.01) + (
                    truth[ids].sum() - sums
                ) ** 2 / other.clip(min=0.01)
                improvement[(weights < 5) | (other < 5)] = -np.inf
                split = int(improvement.argmax())
                if not np.isfinite(improvement[split]):
                    expanded.append((ids, path))
                    continue
                side = features[ids, split] != 0
                for value in [False, True]:
                    expanded.append(
                        (ids[side == value], path + [(int(cols[split]), value)])
                    )
            leaves = expanded
            # On training records first enable profitable leaves, then the
            # cheapest additional leaves needed to retain copy opportunities.
            benefit = np.array([gains[ix].sum() for ix, _ in leaves])
            seen = np.array([(pt[ix] * keep[ix]).sum() for ix, _ in leaves])
            for fraction in (0.97, 0.99, 1.0):
                take = benefit > 0
                for j in np.argsort(benefit / seen.clip(min=0.01))[::-1]:
                    if seen[take].sum() >= fraction * seen.sum():
                        break
                    if seen[j] > 0:
                        take[j] = True
                chosen = np.zeros(len(keep), bool)
                for yes, (ids, _) in zip(take, leaves):
                    if yes:
                        chosen[ids] = True
                estimated = validation @ chosen
                if (
                    estimated > best
                    and (pc * (keep & chosen)).sum() >= 0.97 * (pc * keep).sum()
                ):
                    best = estimated
                    rules = [path for yes, (_, path) in zip(take, leaves) if yes]
    print(
        "MLP copy calibration",
        round(float(validation @ keep), 1),
        round(float(best), 1),
        "enabled leaves",
        len(rules or []),
        flush=True,
    )
    return rules


def fit(args):
    raw = bytearray(args.initial.read_bytes())
    header, groups = projections(raw)
    assert list(map(int, header.split()[:5])) == [2048, 7, 32, 1, 32]
    codec = (args.tables / "pieces.bin").read_bytes()
    assert codec[:4] == b"PCD1"
    vocab = ContextVocab(args.tables / "contexts.bin", bytes(range(codec[4])))
    start = raw.index(b"\n", raw.index(b"\n") + 1) + 9
    emb = np.unpackbits(
        np.frombuffer(raw, "u1", vocab.size * 256, start).reshape(-1, 256),
        axis=1,
        bitorder="little",
    )
    start += vocab.size * 256 + 8
    read = np.unpackbits(
        np.frombuffer(raw, "u1", codec[4] * 256, start).reshape(-1, 256),
        axis=1,
        bitorder="little",
    )
    bias = np.frombuffer(raw, "<i4", codec[4], start + codec[4] * 256)
    assert np.array_equal(emb[:, ::2], emb[:, 1::2])
    cols = np.flatnonzero(read[:, ::2].any(0))
    assert np.array_equal(cols, np.arange(cols[0], 1024))
    features = emb[:, 2 * cols]
    # The induction model reserves 24 feature pairs between the confidence
    # bit and the first readout column, and later moves retrieval to block four.
    confidence_col = cols[0] - 1 - (24 if args.induction else 0)
    confident = emb[:, 2 * confidence_col].astype(bool)
    ((train, pt), (check, pc)), used_pairs = statistics(
        args, vocab, codec, emb, read, bias
    )
    block = Block(raw, groups[3 if args.induction else 1], 2048)
    if args.induction:
        # Eight additional first-block neuron pairs carry the current symbol.
        used_pairs += 8
        assert np.all(emb[:, 2 * (confidence_col + 1) : 2 * cols[0]] == 0)
    weak = np.ones(vocab.size, bool)
    strong = confident
    # Coordinate fitting holds the other bank's response fixed. The first
    # bank writes one bit and the conditional bank writes up to five.
    for bank in (2, 0):
        if bank == 2:
            old = strong
            tr, cv = train[1] - train[0] * weak, check[1] - check[0] * weak
        else:
            old = weak
            tr, cv = train[0] * (~strong), check[0] * (~strong)
        chosen = query(features, old, tr, cv, pc)
        if chosen is None:
            continue
        indices, signs, cut = chosen
        start = bank * 512
        row = np.tile([True, False], 1024)
        row[2 * cols[indices]] = signs
        row[2 * cols[indices] + 1] = signs
        block.weights["q"][start : start + 512] = pack(row)
        block.thresholds[start : start + 512] = 2 * len(indices) - 4 * cut
        selected = (features[:, indices] == signs).sum(1) >= cut
        if bank == 2:
            strong = selected
        else:
            weak = selected
        print(
            "query bank", bank, "features", len(indices), "threshold", cut, flush=True
        )
    if args.mlp:
        inputs = np.r_[confidence_col, cols]
        rules = fit_hidden(emb[:, 2 * inputs], inputs, confident, train, check, pt, pc)
        if rules is not None:
            assert used_pairs + len(rules) <= 1024
            first = Block(raw, groups[0], 2048)
            for i, path in enumerate(rules, used_pairs):
                for r in (2 * i, 2 * i + 1):
                    first.row("m1", r, path)
            terms = [(i, True) for i in range(used_pairs, used_pairs + len(rules))]
            for r in (2 * confidence_col, 2 * confidence_col + 1):
                first.row("m2", r, terms, True)
                first.const("m2", 2048 + r, True)
            # Strong-query routing reads the confidence produced by the MLP.
            for r in range(1024, 1536):
                block.row("q", r, [(confidence_col, True)])
    args.output.write_bytes(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("initial", "tables", "text", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--induction", action="store_true", help="Use the induction model layout"
    )
    p.add_argument(
        "--mlp",
        action="store_true",
        help="Fit first-block hidden features for the strong query",
    )
    fit(p.parse_args())
