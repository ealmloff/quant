"""Weight-only E2M1 with FP16 absmax scales per 32 weights."""

import torch
import torch.nn.functional as F

LEVELS = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
BLOCK = 32


def encode(weight):
    flat = weight.detach().flatten()
    blocks = F.pad(flat, (0, (-flat.numel()) % BLOCK)).reshape(-1, BLOCK)
    scale = (blocks.abs().amax(dim=1, keepdim=True) / 6).half()
    normalized = blocks.abs() / scale.float().clamp_min(torch.finfo(torch.float32).tiny)
    boundaries = weight.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    code = torch.bucketize(normalized, boundaries).byte() | ((blocks < 0).byte() << 3)
    packed = code[:, ::2] | (code[:, 1::2] << 4)
    return packed, scale


def decode(packed, scale, shape):
    lo, hi = packed & 15, packed >> 4
    code = torch.stack((lo, hi), dim=-1).reshape(-1, BLOCK)
    table = scale.float().new_tensor(LEVELS + tuple(-x for x in LEVELS))
    return (table[code.long()] * scale).flatten()[:shape.numel()].reshape(shape)


def ste(weight):
    packed, scale = encode(weight)
    return weight + (decode(packed, scale, weight.shape) - weight).detach()
