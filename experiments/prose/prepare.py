"""Mix training documents and learn a reversible two-symbol piece vocabulary."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

SYMBOLS = 240
SHORT = 192
PIECES = SHORT + (SYMBOLS - SHORT) * SYMBOLS


def sources(data):
    with (data / "stories-train.txt").open("rb") as f:
        buf = bytearray()
        for line in f:
            if line.strip() == b"<|endoftext|>":
                if buf:
                    yield bytes(buf)
                buf.clear()
            else:
                buf.extend(line)


def wiki(data):
    for path in sorted(data.glob("wiki-train-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=4096, columns=["text"]
        ):
            for line in batch.column(0).to_pylist():
                if line.strip():
                    yield line.encode()


def chunk(iterator, minimum):
    parts, n = [], 0
    for doc in iterator:
        parts.append(doc)
        n += len(doc) + 2
        if n >= minimum:
            break
    return b"\n\n".join(parts) + b"\n\n" if parts else b""


def prepare(data, out, mib, symbols=SYMBOLS, short=SHORT, codebook=None):
    pieces = short + (symbols - short) * symbols
    assert 0 < short < symbols < 256 and pieces >= 256
    out.mkdir(parents=True, exist_ok=True)
    streams = [sources(data), wiki(data)]
    with (out / "train.raw").open("wb") as f:
        for _ in range(mib):
            for stream in streams:
                part = chunk(stream, 512 * 1024)
                if not part:
                    raise ValueError("training source exhausted")
                f.write(part)
    if codebook:
        raw = codebook.read_bytes()
        if not raw.startswith(b"PCD1" + bytes([symbols, short])):
            raise ValueError("codebook dimensions differ from requested codec")
        (out / "pieces.bin").write_bytes(raw)
        return
    with (out / "train.raw").open("rb") as f:
        sample = f.read(12 * 1024**2).decode(errors="ignore")
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    bpe.train_from_iterator(
        sample.splitlines(),
        trainers.BpeTrainer(
            vocab_size=pieces,
            initial_alphabet=alphabet,
            show_progress=False,
            min_frequency=2,
        ),
    )
    # Invert the GPT-2 byte-to-Unicode bijection to recover exact piece bytes.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rest = [byte for byte in range(256) if byte not in direct]
    inv = dict(zip(map(chr, direct + list(range(256, 256 + len(rest)))), direct + rest))
    words = [
        bytes(inv[ch] for ch in bpe.id_to_token(i)) for i in range(bpe.get_vocab_size())
    ]
    assert len(words) == pieces and len(set(words)) == pieces
    freq = [0] * pieces
    for enc in bpe.encode_batch(sample.splitlines()):
        for i in enc.ids:
            freq[i] += 1
    order = sorted(range(pieces), key=lambda i: (-freq[i], i))
    # Group the rare pieces by their spelling. Adjacent pieces share the
    # first code and the transformer learns a conditional second code.
    order[short:] = sorted(order[short:], key=lambda i: words[i])
    with (out / "pieces.bin").open("wb") as f:
        f.write(b"PCD1" + bytes([symbols, short]))
        for i in order:
            f.write(bytes([len(words[i])]) + words[i])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--symbols", type=int, default=SYMBOLS)
    p.add_argument("--short", type=int, default=SHORT)
    p.add_argument(
        "--codebook", type=Path, help="Reuse an existing PCD1 tokenizer exactly"
    )
    a = p.parse_args()
    prepare(a.data, a.out, a.mib, a.symbols, a.short, a.codebook)
