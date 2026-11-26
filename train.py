import sys, json, math, time, os, torch, torch.nn as nn, torch.nn.functional as F

rep, rule, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
d = int(sys.argv[5]) if len(sys.argv) > 5 else 256
L, H, T, B = int(os.environ.get('NL', 4)), int(os.environ.get('NH', 4)), 32, int(os.environ.get('BS', 32))
BINW, BINA = rep not in ('float','fp4'), rep == 'binwa'
if rep == 'fp4':
    from eval.fp4 import ste as fp4_weight
torch.manual_seed(seed); torch.set_num_threads(1)
E = os.environ.get
HB, GI, LRB, STE, WS = int(E('HB', 1)), float(E('GI', -3)), float(E('LRB', 1e-3)), E('STE', 'clip'), float(E('WS', 0.05))
METHOD, P0, SIG, MB, LW = E('METHOD', 'ste'), float(E('P0', 1e-3)), float(E('SIG', 0.02)), int(E('MB', 128)), int(E('LW', 0))
BETA = 1.0

pieces = None
contexts = None
segment_ends = None
if E("PIECES"):
    from eval.piece_control import Vocabulary
    pieces = Vocabulary(E("PIECES"))
    raw = open("input.txt","rb").read()
    cut = len(raw)*9//10
    tr, va = pieces.encode(raw[:cut]), pieces.encode(raw[cut:])
    if E("SEGMENTS"):
        tr, segment_ends = pieces.load_segments(E("SEGMENTS"))
    V = len(pieces.words)
    chars = [w.decode("latin1") for w in pieces.words]
else:
    text = open('input.txt').read()
    chars = sorted(set(text)); V = len(chars)
    data = torch.tensor([chars.index(c) for c in text])
    n = int(0.9 * len(data)); tr, va = data[:n], data[n:]
if E("CONTEXTS"):
    from eval.context_vocab import ContextVocab
    assert rep == "fp4" and pieces is None
    contexts = ContextVocab(E("CONTEXTS"), "".join(chars).encode("ascii"))
    train_ids = contexts.lookup(tr)
    valid_ids = contexts.lookup(va)

def inputs(src, offsets, length=T):
    if contexts:
        return contexts.windows(train_ids if src is tr else valid_ids, offsets, length)
    return src[offsets[:, None] + torch.arange(length)]

def batch(src, g, B=B):
    i = torch.randint(len(src) - T - 1, (B,), generator=g)
    if segment_ends is not None and src is tr:
        while True:
            bad = torch.zeros_like(i, dtype=torch.bool)
            for end in segment_ends[:-1]:
                bad |= (i < end) & (i + T >= end)
            if not bad.any():
                break
            i[bad] = torch.randint(len(src)-T-1, (int(bad.sum()),), generator=g)
    return inputs(src, i), src[i[:,None]+torch.arange(1,T+1)]

def bsign(x):  # forward: +-1, backward: clipped identity
    h = torch.where(x >= 0, 1.0, -1.0)
    if STE == 'soft' and TRAIN: return torch.tanh(BETA * x)
    c = x if STE == 'ident' else torch.tanh(x) if STE == 'tanh' else x.clamp(-1, 1)
    return c + (h - c).detach()
def med3(a, b, c):  # equals majority on +-1 inputs
    return a + b + c - torch.maximum(torch.maximum(a, b), c) - torch.minimum(torch.minimum(a, b), c)

class Lin(nn.Module):
    def __init__(s, i, o, bias_init=0.0):
        super().__init__()
        s.i = i
        s.w = nn.Parameter(torch.randn(o, i) * (WS if BINW else i ** -0.5))
        s.g = nn.Parameter(torch.ones(o)); s.b = nn.Parameter(torch.full((o,), bias_init))
    def forward(s, x):
        if BINW:  # +-1 weights; gain and bias fold into an integer threshold when the output is binarized
            return (x @ bsign(s.w).t()) * (s.i ** -0.5) * s.g + s.b
        weight = fp4_weight(s.w) if rep == 'fp4' else s.w
        return x @ weight.t() + s.b


K = 2 if rule in ('gate', 'maj', 'tog', 'latch') else 1          # outputs per sublayer
def init_bias():                                 # start each rule near "keep the stream"
    b = torch.zeros(K * d)
    if rule == 'xor': b -= GI
    if rule in ('gate', 'tog'): b[d:] = GI
    if rule == 'latch': b += GI
    if rule == 'maj': b[:d] = -GI; b[d:] = GI
    return b

class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.qkv = Lin(d, 3 * d); s.ao = Lin(d, K * d); s.m1 = Lin(d, 4 * d); s.m2 = Lin(4 * d, K * d)
        with torch.no_grad(): s.ao.b.copy_(init_bias()); s.m2.b.copy_(init_bias())
        s.rel = nn.Parameter(torch.zeros(H, T)); s.th = nn.Parameter(torch.ones(H))
    def read(s, x):
        return bsign(x) if BINA else x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    def attn(s, x):
        Bn, Tn, _ = x.shape; dh = d // H
        q, k, v = [t.view(Bn, Tn, H, dh).transpose(1, 2) for t in s.qkv(x).chunk(3, -1)]
        idx = (torch.arange(Tn)[:, None] - torch.arange(Tn)[None, :]).clamp(min=0)
        causal = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
        if BINA:
            q, k, v = bsign(q), bsign(k), bsign(v)
            rb = s.rel[:, idx] * dh ** 0.5; rb = rb + (rb.round() - rb).detach()
            sc = q @ k.transpose(-1, -2) + rb                       # integer Hamming scores
            z = (sc - s.th.view(1, H, 1, 1) * dh ** 0.5) / (dh ** 0.5 / 2)
            soft = torch.sigmoid(z); m = soft + ((z > 0).float() - soft).detach()   # 0/1 mask
            m = m * causal
            y = (m @ v) / (m.sum(-1, keepdim=True).detach().sqrt() + 1)             # per-channel vote count
            y = bsign(y)
        else:
            sc = q @ k.transpose(-1, -2) * dh ** -0.5 + s.rel[:, idx]
            y = F.softmax(sc.masked_fill(~causal, -1e9), -1) @ v
        return s.ao(y.transpose(1, 2).reshape(Bn, Tn, d))
    def mlp(s, x):
        h = s.m1(x)
        return s.m2(bsign(h) if BINA else F.gelu(h))
    def update(s, st, raw):
        sq = bsign if BINA else torch.tanh
        if rule == 'sum': return st + (sq(raw) if BINA else raw)
        if rule == 'clip': return (st + (sq(raw) if BINA else raw)).clamp(-3, 3)
        if rule == 'xor': return st * sq(raw)
        if rule == 'over': return sq(raw)
        a, b = raw.chunk(2, -1)
        if rule == 'gate':
            g = (bsign(b) + 1) / 2 if BINA else torch.sigmoid(b)
            return st + g * (sq(a) - st)
        if rule == 'maj': return med3(st, sq(a), sq(b))
        g01 = (lambda t: (bsign(t) + 1) / 2) if BINA else torch.sigmoid
        if rule == 'tog': return st * (1 + g01(b) * (sq(a) - 1))
        if rule == 'latch':
            se, re = g01(a), g01(b)
            return se + (1 - se) * ((1 - re) * st - re)
    def forward(s, st, flips=None):
        a = s.update(st, s.attn(s.read(st)))
        b = s.update(a, s.mlp(s.read(a)))
        if flips is not None:
            flips += [((st >= 0) != (a >= 0)).float().mean().item(), ((a >= 0) != (b >= 0)).float().mean().item()]
        return b

class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Parameter(torch.randn(contexts.size if contexts else V + int(pieces is not None), d) * (WS if BINW else 1.0))
        s.blocks = nn.ModuleList([Block() for _ in range(L)])
        s.head = nn.Parameter(torch.randn(V, d) * (WS if BINW else d ** -0.5)); s.scale = nn.Parameter(torch.tensor(1.0)); s.hb = nn.Parameter(torch.zeros(V))
    def forward(s, x, stats=None, noise=0.0, gen=None):
        e = (fp4_weight(s.emb) if rep == 'fp4' else s.emb)[x]
        if BINW: st = bsign(e)
        else: st = e if rule in ('sum', 'clip') else torch.tanh(e)
        flips = [] if stats is not None else None
        def nz(t): return t * torch.where(torch.rand(t.shape, generator=gen) < noise, -1.0, 1.0) if noise > 0 else t
        st = nz(st)
        for b in s.blocks: st = nz(b(st, flips))
        if stats is not None: stats['flips'] = flips
        if stats is not None: stats['levels'] = int(st.unique().numel()); stats['maxabs'] = float(st.abs().max())
        r = s.blocks[0].read(st)
        w = bsign(s.head) if BINW else fp4_weight(s.head) if rep == 'fp4' else s.head
        return (r @ w.t()) * (d ** -0.5 if BINW else 1.0) * s.scale + s.hb * HB

TRAIN = True
m = Model()
if (pieces or contexts) and E("PIECE_BIAS_PRIOR") == "1":
    with torch.no_grad():
        counts = tr.bincount(minlength=V).float() + 1
        m.hb.copy_((counts / counts.mean()).log())
if E("CONTEXT_TARGETS") and not E("LOAD_E2M1"):
    from eval.context_prior import initialize
    initialize(m,contexts,train_ids,tr,E("CONTEXT_TARGETS"))
isw = lambda n_: n_.endswith('.w') or n_ in ('emb', 'head')
def packed_header():
    from eval.fp4 import piece_header
    if contexts:
        import struct
        return struct.pack("<4sQ5I", b"E2C1", contexts.signature, V, d, L, H, contexts.size)
    return piece_header(pieces.signature,V,d,L,H) if pieces else b"E2M1"

if E('LOAD_E2M1'):
    from eval.fp4 import load_packed, piece_header
    header = packed_header()
    load_packed(m, E('LOAD_E2M1'), isw, header)
    fp4_weight = lambda w: w
    TRAIN = False
    m.eval()
    ref=torch.jit.load(E('TRACE')).eval()
    with torch.inference_mode():
        for start in range(0,256,32):
            for length in [1,7,32]:
                ctx=inputs(va,torch.tensor([start]),length)
                torch.testing.assert_close(m(ctx),ref(ctx))
    print("Packed E2M1 reload matches traced logits at 24 prefixes")
    sys.exit(0)
weight_lr = float(E('WEIGHT_LR', 1e-3))
opt = torch.optim.AdamW([dict(params=[p for n_, p in m.named_parameters() if isw(n_)], lr=weight_lr), dict(params=[p for n_, p in m.named_parameters() if not isw(n_)], lr=LRB)], weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [weight_lr, LRB], total_steps=steps, pct_start=0.05)
gt = torch.Generator().manual_seed(seed); gv = torch.Generator().manual_seed(1234)
vb = [batch(va, gv) for _ in range(10)]
out = dict(rep=rep, rule=rule, seed=seed, d=d, method=METHOD, steps=[], train=[], val=[], secs_at=[], done=False)
EV = 200 if METHOD == 'ste' else 1000
RD = os.environ.get('RUNS', 'runs'); os.makedirs(RD, exist_ok=True); path = f'{RD}/{rep}_{rule}_{d}_{seed}_{METHOD}.json'
run, t0 = None, time.time()
for it in range(steps + 1):
    if it % EV == 0 or it == steps:
        TRAIN = False; m.eval(); stats = {}
        with torch.no_grad(): v = sum(F.cross_entropy(m(x, stats).view(-1, V), y.view(-1)).item() for x, y in vb) / len(vb)
        m.train(); TRAIN = True; BETA = 1 + 9 * it / steps
        out['steps'].append(it); out['secs_at'].append(time.time() - t0); out['val'].append(v); out['train'].append(run); out.update(stats)
        json.dump(out, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
        print(it, run, v, round(time.time() - t0), flush=True)
    if it == steps: break
    if METHOD == 'mezo':   # forward-only: flip random weight bits, keep them only if the same batch gets better
        with torch.no_grad():
            if it == 0:
                for n_, p in m.named_parameters():
                    if isw(n_): p.copy_(torch.where(p >= 0, 1.0, -1.0))
                PS = list(m.named_parameters()); acc = 0
            x, y = batch(tr, gt, MB)
            l0 = F.cross_entropy(m(x).view(-1, V), y.view(-1)).item()
            frac = 0.5 * (1 + math.cos(math.pi * it / steps)); pt = P0 * (0.05 + 0.95 * frac)
            chosen = [PS[torch.randint(len(PS), (1,)).item()]] if LW else PS
            undo = []
            for n_, p in chosen:
                if isw(n_): dl = torch.where(torch.rand_like(p) < pt * (len(PS) if LW else 1), -1.0, 1.0); p.mul_(dl); undo.append((p, dl, True))
                else: dl = torch.randn_like(p) * SIG * (0.05 + 0.95 * frac); p.add_(dl); undo.append((p, dl, False))
            l1 = F.cross_entropy(m(x).view(-1, V), y.view(-1)).item()
            if l1 >= l0:
                for p, dl, w in undo: p.mul_(dl) if w else p.sub_(dl)
            else: acc += 1
            run = min(l0, l1) if run is None else 0.98 * run + 0.02 * min(l0, l1)
            if it % EV == EV - 1: out['accept'] = acc / EV; acc = 0
        continue
    x, y = batch(tr, gt)
    if pieces is not None:
        x[::2, 0] = V
    loss = F.cross_entropy(m(x).view(-1, V), y.view(-1))
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    if BINW:
        with torch.no_grad():
            for p_name, p in m.named_parameters():
                if p_name.endswith('.w') or p_name in ('emb', 'head'): p.clamp_(-1, 1)
    run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()

TRAIN = False; m.eval(); ctx = va[:T][None].clone(); g = torch.Generator().manual_seed(0); gen = []
if pieces or contexts:
    assert rep == 'fp4'
    out["fit_seconds"] = time.time() - t0
    out.update(batch=B, heads=H, layers=L, updates=steps)
    from eval.fp4 import encode, decode, piece_header
    with torch.no_grad():
        # Freeze the same decoded values that the training forward pass used.
        from pathlib import Path
        packed = bytearray(packed_header())
        for name, param in m.named_parameters():
            if isw(name):
                codes, scales = encode(param)
                packed.extend(codes.numpy().tobytes())
                packed.extend(scales.numpy().tobytes())
                param.copy_(decode(codes, scales, param.shape))
            else:
                packed.extend(param.detach().numpy().tobytes())
        Path(path+".e2m1").write_bytes(packed)
        out['checkpoint_bytes'] = len(packed)
        out['weight_bytes_with_scales'] = sum(((p.numel()+31)//32)*18 for n,p in m.named_parameters() if isw(n))
        fp4_weight = lambda x: x
        # Trace once to avoid Python dispatch overhead during byte decoding.
        frozen = torch.jit.freeze(torch.jit.trace(m, (torch.zeros((1,T),dtype=torch.long),),check_trace=False).eval())
        for length in [1,7,T]:
            sample=va[:length].view(1,-1)
            torch.testing.assert_close(frozen(sample),m(sample))
        torch.jit.save(frozen, path+'.forward')
        starts = [int(i) for i in open('eval/float-b128-windows.txt').read().split()]
        if pieces:
            out['byte_window_losses'] = pieces.score(frozen, raw[cut:], starts)
            print('byte_loss', sum(out['byte_window_losses'])/len(starts), flush=True)
if E('FINAL_WINDOWS'):
    # Independent scoring, after all parameter updates. Keep one loss per
    # window to allow paired uncertainty estimates on the same target text.
    with torch.no_grad():
        offsets = [int(i) for i in open(E('FINAL_WINDOWS')).read().split()]
        def score_windows(starts):
            losses = []
            for offset in range(0, len(starts), B):
                pos = torch.tensor(starts[offset:offset+B])[:, None] + torch.arange(T)
                scores = m(inputs(va,pos[:,0])).reshape(-1, V)
                ce = F.cross_entropy(scores, va[pos+1].flatten(), reduction='none')
                losses.extend(ce.reshape(-1, T).mean(1).tolist())
            return losses
        out['window_losses'] = score_windows(offsets)
        out['full_window_losses'] = score_windows(list(range(0, len(va)-T, T)))
if contexts:
    assert E('FINAL_WINDOWS')
    out.update(done=True,secs=time.time()-t0)
    json.dump(out, open(path, 'w'))
    sys.exit(0)
with torch.no_grad():
    for _ in range(300):
        p = F.softmax(m(ctx[:, -T:])[0, -1], -1); nx = torch.multinomial(p, 1, generator=g)
        gen.append(chars[nx.item()]); ctx = torch.cat([ctx, nx[None]], 1)
out['noise_p'] = [0, .002, .005, .01, .02, .05, .1, .2]; out['noise_loss'] = []
with torch.no_grad():
    for p in out['noise_p']:
        gn = torch.Generator().manual_seed(7)
        out['noise_loss'].append(sum(F.cross_entropy(m(x, noise=p, gen=gn).view(-1, V), y.view(-1)).item() for x, y in vb) / len(vb))
out['sample'] = ''.join(gen); out['done'] = True; out['secs'] = time.time() - t0
json.dump(out, open(path, 'w'))
