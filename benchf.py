"""Single-core float32 prefill on the same validation contexts as bintrain."""
import os
import sys
import time

import torch

width, batch = int(sys.argv[1]), int(sys.argv[2])
source = open('train.py').read().split('TRAIN = True')[0]
sys.argv = ['train.py', 'float', 'sum', '0', '1', str(width)]
config = {}
exec(source, config)
model = config['Model']().eval()
mode = os.environ.get('BENCH_MODE', 'logits')
assert mode in ('logits', 'distribution', 'decode')
if mode != 'logits':
    from eval.fp4 import encode, decode
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith('.w') or name in ('emb', 'head'):
                parameter.copy_(decode(*encode(parameter), parameter.shape))
validation = config['va']
context = config['T']

# Mirror the Rust trainer's SplitMix64 validation sampler.
mask = (1 << 64) - 1
state = 1234
tokens = []
for _ in range(256):
    state = (state + 0x9E3779B97F4A7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    offset = (z ^ (z >> 31)) % (len(validation) - context - 1)
    tokens.append(validation[offset:offset + context])
if mode == 'distribution':
    with open('eval/float-b128-windows.txt') as f:
        tokens = [validation[int(s):int(s)+context] for s in f.read().split()]
batches = [torch.stack([tokens[(i + j) % len(tokens)] for j in range(batch)])
           for i in range(0, len(tokens), batch)]
reps = int(os.environ.get('REPS', max(20, 2000 // batch)))
with torch.inference_mode():
    if mode == 'decode':
        # Uncached autoregressive decoding of a single sequence. Use the
        # common 32-character window after each sampled character.
        assert batch == 1
        seq = batches[0]
        generator = torch.Generator().manual_seed(99)
        def next_token(seq):
            probs = model(seq)[0, -1].softmax(0)
            sample = torch.multinomial(probs, 1, generator=generator)
            return torch.cat((seq[:, 1:], sample.view(1, 1)), dim=1)
        for _ in range(5):
            seq = next_token(seq)
        start = time.perf_counter()
        for _ in range(reps):
            seq = next_token(seq)
        micros = (time.perf_counter() - start) * 1e6 / reps
        print(f'predecoded E2M1 CPU PyTorch, {mode}, d={width}, batch={batch}: {micros:.2f} us/token')
        sys.exit()
    for i in range(5):
        model(batches[i % len(batches)])
    start = time.perf_counter()
    for i in range(reps):
        logits = model(batches[i % len(batches)])
        if mode == 'distribution':
            logits.softmax(-1)
    micros = (time.perf_counter() - start) * 1e6 / (reps * batch * context)
precision = 'float' if mode == 'logits' else 'predecoded E2M1 CPU PyTorch'
print(f'{precision} d={width} batch={batch}, {mode}: {micros:.2f} us/token')
