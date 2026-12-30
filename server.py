import re
import json, glob, os, sys
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
ROOT = os.path.dirname(os.path.abspath(__file__))
DEF = dict(rule='gate', seed='0', d='128', steps='1600', bsz='32', r0='1e-3', rb='0.02', wmul='3', dec='4', loc='0', rend='0.05', pinit='0')
TUNED = dict(DEF, wmul='1.5', r0='3e-3', dec='8', pinit='1', rb='0.1')
def exps():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'sw', '*.json'))):
        try: r = json.load(open(f))
        except Exception: continue
        name = os.path.basename(f)[:-5].split('_', 4)[-1]
        try: args = open(os.path.join(ROOT, 'sw', name + '.args')).read().strip()
        except Exception: args = ''
        cfg = dict(DEF); cfg.update(a.split('=', 1) for a in args.split() if '=' in a)
        d = r['d']; k = 1 if r['rule'] in ('xor', 'over') else 2
        mh = int(cfg.get('mh', 4))
        fam = all(cfg[x] == TUNED[x] for x in TUNED if x not in ('d', 'seed'))
        block_bits = int(cfg.get('layers', 4)) * (3 + k + mh + mh * k) * d * d // int(cfg.get('fan', 1)) * (2 if 'tern' in cfg else 1)
        hx = int(cfg.get('hx', 0))
        read_width = d * (int(cfg.get('layers', 4)) + 1 if cfg.get('dr') == '1' else 1)
        estimated_bits = block_bits + 65 * d + 65 * (hx or 1) * d + hx * d * read_width
        out.append(dict(kind='binary', name=name, args=args, tuned=fam, d=d, seed=r['seed'], rule=r['rule'], bits=r.get('weight_bits', estimated_bits),
                        optimizer_variant=r.get('optimizer_variant'), history_order=r.get('history_order'),
                        layers=r.get('layers', int(cfg.get('layers', 4))), context_probe=r.get('context_probe'), context_probe_one=r.get('context_probe_one'), paired_float_val=r.get('paired_float_val'),
                        steps=r['steps'], val=r['val'], train=r['train'], secs_at=r['secs_at'], done=r.get('done', False), threads=r.get('threads') or int(cfg.get('threads', 8)), batch=r.get('batch', int(cfg['bsz'])), full_val=r.get('full_val'), logits_us_tok=r.get('logits_us_tok'), ms_step=r.get('ms_step'), sample=r.get('sample')))
    for f in sorted(glob.glob(os.path.join(ROOT, 'diag', 'float*', 'float_sum_*.json'))):
        try: r = json.load(open(f))
        except Exception: continue
        d = r['d']; m = re.search(r'floatL(\d+)_', f); nl = int(m.group(1)) if m else 4; mb = re.search(r'_b(\d+)/', f); bs = '_b' + mb.group(1) if mb else ''
        out.append(dict(kind='float', name='float' + str(d) + ('' if nl == 4 else '_L%d' % nl) + bs, args='float32 weights and activations, AdamW', tuned=True, d=d, layers=nl, seed=r['seed'], rule='sum', bits=32 * (12 * nl * d * d + 130 * d),
                        paired_float_val=r['val'][-1] if bs == '_b128' else None,
                        steps=r['steps'], val=r['val'], train=r['train'], secs_at=r['secs_at'], done=r.get('done', False), threads=1, batch=int(mb.group(1)) if mb else 32, timing_note=r.get('timing_note'), sample=r.get('sample')))
    return out
class H(SimpleHTTPRequestHandler):
    def __init__(s, *a, **k): super().__init__(*a, directory=os.path.join(ROOT, 'web'), **k)
    def log_message(s, *a): pass
    def do_GET(s):
        if s.path.startswith('/api/exp'):
            b = json.dumps(exps()).encode()
            s.send_response(200); s.send_header('Content-Type', 'application/json'); s.send_header('Cache-Control', 'no-store')
            s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
        elif s.path.startswith('/api/runs'):
            best = {}
            for dn in ('runs', 'runs2'):
                for f in sorted(glob.glob(os.path.join(ROOT, dn, '*.json'))):
                    try: r = json.load(open(f))
                    except Exception: continue
                    k = os.path.basename(f)
                    if k not in best or r.get('done'): best[k] = r
            runs = list(best.values())
            b = json.dumps(runs).encode()
            s.send_response(200); s.send_header('Content-Type', 'application/json'); s.send_header('Cache-Control', 'no-store')
            s.send_header('Content-Length', str(len(b))); s.end_headers(); s.wfile.write(b)
        else: super().do_GET()
ThreadingHTTPServer(('0.0.0.0', int(sys.argv[1]) if len(sys.argv) > 1 else 8765), H).serve_forever()
