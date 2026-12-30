"""Read the byte-context input vocabulary and index windows causally."""

from pathlib import Path
import numpy as np
import torch


class ContextVocab:
    def __init__(self, path, alphabet):
        raw = Path(path).read_bytes()
        assert raw[:4] == b"CTX1" and raw[4] == len(alphabet)
        assert raw[5 : 5 + len(alphabet)] == alphabet
        data = iter(raw[5 + len(alphabet) :])
        prev = b""
        keys = [i + 1 for i in range(len(alphabet))]
        for code in data:
            n, tail = divmod(code, 16)
            assert n <= len(prev) and 2 <= n + tail <= 8 and tail > 0
            prev = prev[:n] + bytes(next(data) for _ in range(tail))
            keys.append(int.from_bytes(prev, "little"))
        self.size = len(keys)
        self.keys = np.array(keys, dtype=np.uint64)
        assert len(np.unique(self.keys)) == self.size
        self.order = np.argsort(self.keys)
        self.sorted = self.keys[self.order]
        self.signature = 0xCBF29CE484222325
        for byte in raw:
            self.signature = ((self.signature ^ byte) * 0x100000001B3) & ((1 << 64) - 1)

    def lookup(self, ids):
        ids = np.asarray(ids)
        out = np.empty((len(ids), 8), dtype=np.int32)
        out[:, 0] = ids
        key = ids.astype(np.uint64) + 1
        for k in range(1, 8):
            key[k:] |= (ids[:-k].astype(np.uint64) + 1) << (8 * k)
            hit = np.searchsorted(self.sorted, key).clip(max=self.size - 1)
            out[:, k] = np.where(
                self.sorted[hit] == key, self.order[hit], out[:, k - 1]
            )
        return torch.from_numpy(out)

    @staticmethod
    def windows(table, starts, length=32):
        p = torch.arange(length)
        return table[starts[:, None] + p, p.clamp(max=7)].long()
