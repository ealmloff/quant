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
batches = [torch.stack([tokens[(i + j) % len(tokens)] for j in range(batch)])
           for i in range(0, len(tokens), batch)]
reps = int(os.environ.get('REPS', max(20, 2000 // batch)))
with torch.inference_mode():
    for i in range(5):
        model(batches[i % len(batches)])
    start = time.perf_counter()
    for i in range(reps):
        model(batches[i % len(batches)])
    micros = (time.perf_counter() - start) * 1e6 / (reps * batch * context)
print(f'float d={width} batch={batch}: {micros:.2f} us/token')
