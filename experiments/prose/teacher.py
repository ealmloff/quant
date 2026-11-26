"""Export binary supervision for student blocks from causal GPT-2 prefix states."""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2Model, GPT2TokenizerFast


def vocabulary(path):
    data = path.read_bytes()
    assert data[:4] == b"PCD1"
    words = []
    p = 6
    while p < len(data):
        n = data[p]
        words.append(data[p + 1 : p + n + 1])
        p += n + 1
    sig = 0xCBF29CE484222325
    for b in data:
        sig = ((sig ^ b) * 0x100000001B3) % (1 << 64)
    return words, sig


def prepare(args):
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(185)
    words, sig = vocabulary(args.codec)
    ids = {w: i for i, w in enumerate(words)}
    maxlen = max(map(len, words))
    v = len(words)
    tok = GPT2TokenizerFast.from_pretrained(args.teacher)
    teacher = GPT2Model.from_pretrained(args.teacher).eval()
    # Force piece boundaries so the teacher state cannot see beyond the
    # current prefix, including when a student piece splits a GPT-2 token.
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    others = [i for i in range(256) if i not in direct]
    byte_map = dict(
        zip(direct + others, map(chr, direct + list(range(256, 256 + len(others)))))
    )
    teacher_ids = [
        [
            t.id
            for t in tok.backend_tokenizer.model.tokenize(
                "".join(byte_map[b] for b in w)
            )
        ]
        for w in words
    ]
    assert all(teacher_ids)
    data = args.corpus.read_bytes()
    train = memoryview(data)[: len(data) * 9 // 10]

    def window():
        p = rng.integers(0, len(train) - 2048).item()
        ids_out = []
        for _ in range(33):
            k = maxlen
            while bytes(train[p : p + k]) not in ids:
                k -= 1
            ids_out.append(ids[bytes(train[p : p + k])])
            p += k
        return ids_out

    d = args.width
    # Retain teacher vocabulary directions that distinguish student pieces.
    e = teacher.wte.weight.detach().numpy()
    emb = np.stack([e[seq].mean(axis=0) for seq in teacher_ids])
    centered = emb - emb.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
    proj = torch.from_numpy((axes[:, -d:] @ rotation).astype(np.float32))
    input_signs = np.packbits(centered @ proj.numpy() >= 0, axis=1, bitorder="little")
    readout = np.zeros((v, d), np.int64)
    seen = np.zeros(v, np.int64)
    calibrate = 128
    total = args.windows + calibrate
    centers = None
    sums = np.zeros((2, d), np.float64)
    with args.output.open("wb") as out, torch.inference_mode():
        out.write(struct.pack("<4sQIIII", b"BDT1", sig, d, 2, 32, args.windows))
        for start in range(0, total, 16):
            rows = np.array(
                [window() for _ in range(min(16, total - start))], dtype=np.uint16
            )
            inputs = []
            offsets = []
            for row in rows:
                segments = [teacher_ids[i] for i in row[:-1]]
                offsets.append(np.cumsum([len(x) for x in segments]) - 1)
                inputs.append(sum(segments, []))
            pad = torch.zeros((len(rows), max(map(len, inputs))), dtype=torch.long)
            for j, seq in enumerate(inputs):
                pad[j, : len(seq)] = torch.tensor(seq)
            states = teacher(
                pad, output_hidden_states=True, use_cache=False
            ).hidden_states
            # Only gather unpadded positions. GPT-2 attention is causal.
            gathered = torch.stack(
                [
                    state[
                        torch.arange(len(rows))[:, None],
                        torch.from_numpy(np.stack(offsets)),
                    ]
                    @ proj
                    for state in (states[5], states[-1])
                ]
            ).numpy()
            if start < calibrate:
                sums += gathered.sum(axis=(1, 2))
                continue
            if centers is None:
                centers = sums / (32 * calibrate)
            signs = gathered >= centers[:, None, None, :]
            packed = np.packbits(signs, axis=-1, bitorder="little")
            for j, row in enumerate(rows):
                out.write(row.astype("<u2").tobytes())
                out.write(packed[:, j].tobytes())
            np.add.at(
                readout,
                rows[:, 1:].ravel(),
                signs[-1].reshape(-1, d).astype(np.int32) * 2 - 1,
            )
            np.add.at(seen, rows[:, 1:].ravel(), 1)
            if (start + 16 - calibrate) % 512 == 0:
                print(start + 16 - calibrate, "teacher windows", flush=True)
    observed = readout.sum(axis=0) / seen.sum()
    init = readout - seen[:, None] * observed
    head_signs = np.packbits(init >= 0, axis=1, bitorder="little")
    with args.output.with_suffix(".init").open("wb") as f:
        f.write(struct.pack("<4sQII", b"BDI1", sig, v, d))
        f.write(input_signs.tobytes())
        f.write(head_signs.tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["teacher", "codec", "corpus", "output"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--windows", type=int, default=8192)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    prepare(p.parse_args())
