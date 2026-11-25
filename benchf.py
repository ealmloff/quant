import sys, time, torch
d, B = sys.argv[1], int(sys.argv[2])
src = open('train.py').read().split("TRAIN = True")[0]
sys.argv = ['train.py', 'float', 'sum', '0', '1', d]
g = {}; exec(src, g)
m = g['Model'](); x = torch.randint(0, g['V'], (B, 32))
with torch.no_grad():
    for _ in range(5): m(x)
    n = max(20, 2000 // B); t = time.perf_counter()
    for _ in range(n): m(x)
    print(f"float d={d} batch={B}: {(time.perf_counter()-t)*1e6/(n*B*32):.2f} us/token")
