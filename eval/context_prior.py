"""Initialize an E2M1 baseline from the same smoothed targets as unary binary weights."""

from pathlib import Path
import struct
import numpy as np
import torch


def initialize(model, vocab, ids, train, path):
    data = Path(path).read_bytes()
    magic, signature, n, v = struct.unpack_from("<4sQII", data)
    assert magic == b"TGT1" and signature == vocab.signature and n == vocab.size
    q = np.frombuffer(data, "<f4", offset=20).reshape(n, v)
    freq = np.bincount(ids[:-1, -1], minlength=n) + 1
    p = (np.bincount(train, minlength=v) + 1).astype(float, copy=False)
    p /= p.sum()
    mat = np.log(q / p[None, :])
    mat -= np.sum(mat * p, 1)[:, None]
    wc = np.sqrt(p)[None, :]
    d = model.emb.shape[1]
    _, _, vt = np.linalg.svd(mat * np.sqrt(freq)[:, None] * wc, full_matrices=False)
    basis = vt[: d - 1]
    emb = (mat * wc) @ basis.T
    norm = np.linalg.norm(emb, axis=1)
    limit = np.quantile(norm, 0.999)
    emb *= np.minimum(1, limit / norm.clip(min=1e-10))[:, None]
    emb = (
        np.c_[emb, np.sqrt(np.maximum(1e-8, limit**2 - (emb * emb).sum(1)))]
        / limit
        * np.sqrt(d)
    )
    head = np.c_[(basis / wc).T, np.zeros(v)] * limit / np.sqrt(d)
    if emb.shape[1] < d:
        # With more hidden channels than output classes the SVD has fewer
        # than d-1 directions. An isometric expansion uses all channels and
        # preserves row norms and every pre-quantization output logit.
        rng = np.random.default_rng(991)
        rotation, _ = np.linalg.qr(rng.normal(size=(d, emb.shape[1])))
        emb = emb @ rotation.T
        head = head @ rotation.T
    with torch.no_grad():
        model.emb.copy_(torch.from_numpy(emb))
        model.head.copy_(torch.from_numpy(head))
        model.hb.copy_(torch.from_numpy(np.log(p)))
        for block in model.blocks:
            block.ao.w.mul_(0.03)
            block.m2.w.mul_(0.03)
