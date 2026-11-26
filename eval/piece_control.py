"""Reference tokenization and byte scoring for the subword E2M1 control."""
from pathlib import Path
import struct
import numpy as np
import torch


class Vocabulary:
    def __init__(self, path):
        data = Path(path).read_bytes()
        assert data[:4] in (b"UNI1", b"UNI2")
        self.words = []
        self.trie = {}
        canonical = bytearray(b"UNI1")
        p = 4
        while p < len(data):
            if data[:4] == b"UNI2":
                prefix,n,score=struct.unpack_from("<BBh",data,p)
                assert prefix <= (len(self.words[-1]) if self.words else 0)
                p+=4
                word=(self.words[-1][:prefix] if prefix else b"")+data[p:p+n]
            else:
                n, score = struct.unpack_from("<Bh", data, p)
                p+=3
                word = data[p:p+n]
            canonical.extend(struct.pack("<Bh", len(word), score) + word)
            assert 0 < len(word) <= 32 and len(word) == (prefix+n if data[:4] == b"UNI2" else n)
            node = self.trie
            for b in word:
                node = node.setdefault(b, {})
            assert None not in node, "duplicate piece"
            node[None] = (len(self.words), score)
            self.words.append(word)
            p += n

        self.signature = 0xcbf29ce484222325
        for b in canonical:
            self.signature = ((self.signature ^ b) * 0x100000001b3) & 0xffffffffffffffff

    def load_segments(self, path):
        data = Path(path).read_bytes()
        magic, signature, count = struct.unpack_from("<4sQI", data)
        assert magic == b"SEG1" and signature == self.signature and count > 0
        ends = np.frombuffer(data, "<u4", count=count, offset=16).astype(int)
        ids = torch.from_numpy(np.frombuffer(data, "<u2", offset=16+4*count).astype(np.int64))
        assert ends[-1] == len(ids) and np.all(np.diff(ends)>0) and ids.max()<len(self.words)
        return ids, ends

    def encode(self, text):
        best, last = [-10**18] * (len(text)+1), [0] * (len(text)+1)
        best[0] = 0
        for i in range(len(text)):
            node = self.trie
            for j in range(i, len(text)):
                node = node.get(text[j])
                if node is None:
                    break
                if None in node:
                    idx, score = node[None]
                    if best[i]+score > best[j+1]:
                        best[j+1], last[j+1] = best[i]+score, idx
        result, end = [], len(text)
        if best[end] == -10**18:
            raise ValueError("input contains bytes outside the vocabulary")
        while end:
            idx = last[end]
            result.append(idx)
            end -= len(self.words[idx])
        return torch.tensor(result[::-1], dtype=torch.long)

    @torch.inference_mode()
    def score(self, model, text, starts):
        # Beam one. Every spelling contributes its probability. Only the
        # history passed to the next transformer evaluation is approximated.
        ids = np.arange(len(self.words))
        lens = np.array(list(map(len, self.words)))
        spell = np.zeros((len(ids), max(lens)), dtype=np.uint8)
        for i,w in enumerate(self.words):
            spell[i,:len(w)] = np.frombuffer(w, dtype=np.uint8)
        initial_ids = np.repeat(ids, lens)
        initial_offsets = np.concatenate([np.arange(n) for n in lens])
        def distribution(ctx):
            return model(torch.tensor([ctx]))[0,-1].double().softmax(0).numpy()
        initial = distribution([len(ids)])[initial_ids]
        initial /= initial.sum()
        losses = []
        for s in starts:
            active, offsets, parents = initial_ids, initial_offsets, np.zeros(len(initial),dtype=int)
            mass = initial
            contexts = [[]]
            loss = 0.
            for i,b in enumerate(text[s:s+33]):
                first = spell[active, offsets]
                distribution_bytes = np.bincount(first, weights=mass, minlength=256)
                assert abs(distribution_bytes.sum()-1) < 1e-8
                keep = first == b
                pr = distribution_bytes[b]
                if i:
                    loss -= np.log(pr)
                if i == 32:
                    break
                active, offsets, mass, parents = active[keep], offsets[keep]+1, mass[keep]/pr, parents[keep]
                done = lens[active] == offsets
                if done.any():
                    completed = np.flatnonzero(done)
                    best = completed[mass[completed] == mass[completed].max()]
                    use = best[np.lexsort((parents[best],active[best]))[0]]
                    ctx = (contexts[parents[use]] + [int(active[use])])[-32:]
                    new = mass[done].sum()*distribution(ctx)
                    active = np.concatenate((active[~done], ids))
                    offsets = np.concatenate((offsets[~done], np.zeros_like(ids)))
                    mass = np.concatenate((mass[~done],new))
                    parents = np.concatenate((parents[~done], np.full(len(ids), len(contexts))))
                    contexts.append(ctx)
            losses.append(loss/32)
        return losses
