//! Fully binary transformer trained with Boolean-logic backpropagation.
//! Forward: bit-packed weights and activations, XOR + popcount, integer thresholds.
//! Backward: integer signals; each weight bit accumulates integer flip votes and flips when the votes win.
//! No float latent weights. The only floats are the softmax at the output head (loss and its error signal).
use std::{collections::HashMap, env, fs, time::Instant};

const L: usize = 4;
const H: usize = 4;
const T: usize = 32;
const GC: i32 = 1 << 14; // clamp for backward signals

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

#[derive(Clone, Copy, PartialEq)]
enum Rule { Gate, Tog, Latch, Maj, Xor, Over }
impl Rule {
    fn k(self) -> usize { if matches!(self, Rule::Xor | Rule::Over) { 1 } else { 2 } }
    #[inline]
    fn apply(self, s: u64, a: u64, b: u64) -> u64 {
        match self {
            Rule::Gate => (b & a) | (!b & s),
            Rule::Tog => s ^ (b & !a),
            Rule::Latch => a | (s & !b),
            Rule::Maj => (s & a) | (s & b) | (a & b),
            Rule::Xor => !(s ^ a),
            Rule::Over => a,
        }
    }
}

#[inline] fn rsh(x: i32, sh: u32) -> i32 { if sh == 0 { x } else { (x + (1 << (sh - 1))) >> sh } }
#[inline] fn bit(x: &[u64], i: usize) -> bool { (x[i >> 6] >> (i & 63)) & 1 == 1 }
fn unpack(x: &[u64], out: &mut [i32]) { for (i, o) in out.iter_mut().enumerate() { *o = if bit(x, i) { 1 } else { -1 } } }
/// 0 for a set bit, -1 for a clear one, so (z ^ m) - m = +-z without a multiply.
fn unmask(x: &[u64], out: &mut [i32]) { for (c, &wd) in out.chunks_exact_mut(64).zip(x) { for (k, o) in c.iter_mut().enumerate() { *o = ((wd >> k) & 1) as i32 - 1 } } }

/// Bit matrix, kept both packed (forward) and as +-1 bytes (backward).
struct BitT { rows: usize, wi: usize, w: Vec<u64>, s: Vec<i8> }
impl BitT {
    fn new(rows: usize, wi: usize, rng: &mut Rng) -> BitT {
        let w: Vec<u64> = (0..rows * wi).map(|_| rng.next()).collect();
        let s = (0..rows * wi * 64).map(|i| if (w[i >> 6] >> (i & 63)) & 1 == 1 { 1 } else { -1 }).collect();
        BitT { rows, wi, w, s }
    }
    fn nb(&self) -> usize { self.wi * 64 }
    fn row(&self, r: usize) -> &[u64] { &self.w[r * self.wi..(r + 1) * self.wi] }
    fn flip(&mut self, i: usize) { self.w[i >> 6] ^= 1u64 << (i & 63); self.s[i] = -self.s[i] }
}
use std::arch::x86_64::*;
#[inline(always)] unsafe fn pc256(v: __m256i) -> __m256i {
    let lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    let m = _mm256_set1_epi8(0x0f);
    let c = _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, m)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), m)));
    _mm256_sad_epu8(c, _mm256_setzero_si256())
}
/// Hamming distance of x (wi words) to each of 64 rows.
#[target_feature(enable = "avx2,popcnt")]
unsafe fn hd64(x: &[u64], w: &[u64], wi: usize, out: &mut [u32; 64]) {
    if wi == 2 {
        let xv = _mm256_setr_epi64x(x[0] as i64, x[1] as i64, x[0] as i64, x[1] as i64);
        for k in 0..32 {
            let c = pc256(_mm256_xor_si256(xv, _mm256_loadu_si256(w.as_ptr().add(4 * k) as *const __m256i)));
            let s = _mm256_add_epi64(c, _mm256_unpackhi_epi64(c, c));
            out[2 * k] = _mm256_extract_epi64(s, 0) as u32; out[2 * k + 1] = _mm256_extract_epi64(s, 2) as u32;
        }
    } else if wi % 4 == 0 {
        for k in 0..64 {
            let mut acc = _mm256_setzero_si256();
            for j in (0..wi).step_by(4) {
                acc = _mm256_add_epi64(acc, pc256(_mm256_xor_si256(_mm256_loadu_si256(x.as_ptr().add(j) as *const __m256i), _mm256_loadu_si256(w.as_ptr().add(k * wi + j) as *const __m256i))));
            }
            let lo = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            out[k] = (_mm_extract_epi64(lo, 0) + _mm_extract_epi64(lo, 1)) as u32;
        }
    } else {
        for k in 0..64 { let mut hd = 0u32; for j in 0..wi { hd += (x[j] ^ w[k * wi + j]).count_ones() } out[k] = hd }
    }
}
struct Lin { b: BitT, th: Vec<i32>, wnd: i32, sh: u32 }
impl Lin {
    fn new(wi: usize, rows: usize, wmul: f64, rng: &mut Rng) -> Lin {
        Lin { b: BitT::new(rows, wi, rng), th: vec![0; rows], wnd: (wmul * ((wi * 64) as f64).sqrt()).round() as i32, sh: ((rows as f64).log2() / 2.0).round() as u32 }
    }
    /// out bit r = [ sum_i w_ri x_i + th_r >= 0 ]; win bit r = pre-activation is within the backward window.
    #[inline]
    fn apply(&self, x: &[u64], out: &mut [u64], win: &mut [u64]) {
        let (wi, nb) = (self.b.wi, self.b.nb() as i32);
        let x = &x[..wi];
        for (((o, wn), wc), tc) in out.iter_mut().zip(win.iter_mut()).zip(self.b.w.chunks_exact(64 * wi)).zip(self.th.chunks_exact(64)) {
            let mut hds = [0u32; 64];
            unsafe { hd64(x, wc, wi, &mut hds) }
            let (mut ob, mut wb) = (0u64, 0u64);
            for k in 0..64 {
                let pre = nb - 2 * hds[k] as i32 + tc[k];
                ob |= ((pre >= 0) as u64) << k; wb |= ((pre.abs() <= self.wnd) as u64) << k;
            }
            *o = ob; *wn = wb;
        }
    }
    /// z = signal at each output's pre-activation. Writes the input signal to `gin`.
    fn back(&self, z: &[i32], gin: &mut [i32]) {
        let nb = self.b.nb(); let gin = &mut gin[..nb];
        gin.fill(0);
        for r in 0..self.b.rows {
            let zr = z[r]; if zr == 0 { continue }
            for (g, &s) in gin.iter_mut().zip(&self.b.s[r * nb..(r + 1) * nb]) { *g += zr * s as i32 }
        }
        for g in gin.iter_mut() { *g = rsh(*g, self.sh).clamp(-GC, GC) }
    }
}
impl Lin {
    /// Weight and threshold votes for one sequence: vote(r, i) = sum over tokens of z(token, r) * x(token, i).
    fn votes(&self, x: &[u64], z: &[i32], gw: &mut [i32], gth: &mut [i32], xb: &mut [i32]) {
        let (nb, rows, wi) = (self.b.nb(), self.b.rows, self.b.wi);
        for p in 0..T { unmask(&x[p * wi..(p + 1) * wi], &mut xb[p * nb..(p + 1) * nb]) }
        for r in 0..rows {
            let g = &mut gw[r * nb..(r + 1) * nb];
            for p in 0..T {
                let zr = z[p * rows + r]; if zr == 0 { continue }
                gth[r] += zr;
                for (g, &m) in g.iter_mut().zip(&xb[p * nb..(p + 1) * nb]) { *g += (zr ^ m) - m }
            }
        }
    }
}
struct Layer { qkv: Lin, ao: Lin, m1: Lin, m2: Lin, att: Vec<i32> } // att = H thresholds then H*T relative biases
struct Model { d: usize, w: usize, v: usize, rule: Rule, emb: BitT, layers: Vec<Layer>, head: BitT, hb: Vec<i32>, wa: i32 }

struct LT { q: Vec<u64>, qwin: Vec<u64>, y: Vec<u64>, raw1: Vec<u64>, win1: Vec<u64>, mid: Vec<u64>, h: Vec<u64>, hwin: Vec<u64>, raw2: Vec<u64>, win2: Vec<u64>, sel: Vec<u32>, near: Vec<u32> }
struct Tape { xs: Vec<u64>, l: Vec<LT>, g: Vec<i32>, gmid: Vec<i32>, gy: Vec<i32>, gq: Vec<i32>, zq: Vec<i32>, za: Vec<i32>, z1: Vec<i32>, z2: Vec<i32>, xb: Vec<i32>, tmp: Vec<i32> }
type Grad = Vec<Vec<i32>>; // tensor ids: 0 emb, 1 head, 2 head bias, then per layer 3+9l: qkv ao m1 m2 weights, their thresholds, attention ints

impl Model {
    fn new(d: usize, v: usize, rule: Rule, wmul: f64, pinit: usize, rng: &mut Rng) -> Model {
        let w = d / 64; let k = rule.k();
        let init = |lin: &mut Lin| {
            let s = (3.0 * ((lin.b.wi * 64) as f64).sqrt()).round() as i32; // start every gate as "keep the stream"
            for r in 0..lin.b.rows {
                let second = r >= d;
                lin.th[r] = match rule { Rule::Xor => s, Rule::Gate | Rule::Tog => if second { -s } else { 0 }, Rule::Latch => -s, Rule::Maj => if second { -s } else { s }, Rule::Over => 0 };
            }
        };
        let layers = (0..L).map(|_| {
            let mut ao = Lin::new(w, k * d, wmul, rng); let mut m2 = Lin::new(4 * w, k * d, wmul, rng);
            init(&mut ao); init(&mut m2);
            let mut att = vec![0; H + H * T];
            let sg = ((d / H) as f64).sqrt().round() as i32;
            for h in 0..H {
                att[h] = sg;
                // optional prior: head h starts out selecting the token (h + 1) positions back
                if pinit > 0 { for o in 0..T { att[H + h * T + o] = if o == h + 1 { 2 * sg } else { -sg } } }
            }
            Layer { qkv: Lin::new(w, 3 * d, wmul, rng), ao, m1: Lin::new(w, 4 * d, wmul, rng), m2, att }
        }).collect();
        Model { d, w, v, rule, emb: BitT::new(v, w, rng), layers, head: BitT::new(v, w, rng), hb: vec![0; v], wa: ((d / H) as f64).sqrt().round() as i32 }
    }
    fn tape(&self) -> Tape {
        let (w, d) = (self.w, self.d);
        let l = (0..L).map(|_| LT { q: vec![0; T * 3 * w], qwin: vec![0; T * 3 * w], y: vec![0; T * w], raw1: vec![0; T * 2 * w], win1: vec![0; T * 2 * w], mid: vec![0; T * w],
            h: vec![0; T * 4 * w], hwin: vec![0; T * 4 * w], raw2: vec![0; T * 2 * w], win2: vec![0; T * 2 * w], sel: vec![0; T * H], near: vec![0; T * H] }).collect();
        Tape { xs: vec![0; (L + 1) * T * w], l, g: vec![0; T * d], gmid: vec![0; T * d], gy: vec![0; T * d], gq: vec![0; T * 3 * d], zq: vec![0; T * 3 * d], za: vec![0; T * 2 * d], z1: vec![0; T * 4 * d], z2: vec![0; T * 2 * d], xb: vec![0; T * 4 * d], tmp: vec![0; 4 * d] }
    }
    fn grad(&self) -> Grad {
        let mut g = vec![vec![0; self.emb.s.len()], vec![0; self.head.s.len()], vec![0; self.v]];
        for ly in &self.layers {
            for l in [&ly.qkv, &ly.ao, &ly.m1, &ly.m2] { g.push(vec![0; l.b.s.len()]) }
            for l in [&ly.qkv, &ly.ao, &ly.m1, &ly.m2] { g.push(vec![0; l.th.len()]) }
            g.push(vec![0; ly.att.len()]);
        }
        g
    }
    #[inline] fn part(&self, q: &[u64], which: usize, h: usize) -> u64 {
        let dh = self.d / H; let o = which * self.d + h * dh;
        (q[o >> 6] >> (o & 63)) & if dh == 64 { !0 } else { (1u64 << dh) - 1 }
    }
    /// Forward one block, recording everything the backward pass needs. Returns bits flipped by (attention, MLP).
    fn block(&self, li: usize, tp: &mut Tape) -> (u32, u32) {
        let (w, ly, dh, k, n) = (self.w, &self.layers[li], self.d / H, self.rule.k(), T * self.w);
        let (lo, hi) = tp.xs.split_at_mut((li + 1) * n); let (inp, out) = (&lo[li * n..], &mut hi[..n]);
        let t = &mut tp.l[li];
        for p in 0..T { ly.qkv.apply(&inp[p * w..(p + 1) * w], &mut t.q[p * 3 * w..(p + 1) * 3 * w], &mut t.qwin[p * 3 * w..(p + 1) * 3 * w]) }
        let (mut fa, mut fm) = (0, 0);
        t.y.fill(0);
        for p in 0..T {
            let qp = &t.q[p * 3 * w..(p + 1) * 3 * w];
            for h in 0..H {
                let (qh, th) = (self.part(qp, 0, h), ly.att[h]);
                let (mut pl, mut cnt, mut sel, mut near) = ([0u64; 8], 0u32, 0u32, 0u32); // bit-sliced per-channel counters
                for j in 0..=p {
                    let kj = &t.q[j * 3 * w..(j + 1) * 3 * w];
                    let score = dh as i32 - 2 * (qh ^ self.part(kj, 1, h)).count_ones() as i32 + ly.att[H + h * T + (p - j)] - th;
                    if score.abs() <= self.wa { near |= 1 << j }
                    if score > 0 {
                        sel |= 1 << j; cnt += 1;
                        let mut c = self.part(kj, 2, h);
                        for b in pl.iter_mut() { let nc = *b & c; *b ^= c; c = nc; if c == 0 { break } }
                    }
                }
                t.sel[p * H + h] = sel; t.near[p * H + h] = near;
                let need = (cnt + 1) / 2; // majority: ones >= ceil(n/2)
                let (mut gt, mut eq) = (0u64, !0u64);
                for b in (0..8).rev() { if (need >> b) & 1 == 0 { gt |= eq & pl[b]; eq &= !pl[b] } else { eq &= pl[b] } }
                let o = p * self.d + h * dh; t.y[o >> 6] |= ((gt | eq) & if dh == 64 { !0 } else { (1u64 << dh) - 1 }) << (o & 63);
            }
            ly.ao.apply(&t.y[p * w..(p + 1) * w], &mut t.raw1[p * 2 * w..p * 2 * w + k * w], &mut t.win1[p * 2 * w..p * 2 * w + k * w]);
            for i in 0..w {
                let s = inp[p * w + i]; let nw = self.rule.apply(s, t.raw1[p * 2 * w + i], t.raw1[p * 2 * w + w + i]);
                fa += (s ^ nw).count_ones(); t.mid[p * w + i] = nw;
            }
            ly.m1.apply(&t.mid[p * w..(p + 1) * w], &mut t.h[p * 4 * w..(p + 1) * 4 * w], &mut t.hwin[p * 4 * w..(p + 1) * 4 * w]);
            ly.m2.apply(&t.h[p * 4 * w..(p + 1) * 4 * w], &mut t.raw2[p * 2 * w..p * 2 * w + k * w], &mut t.win2[p * 2 * w..p * 2 * w + k * w]);
            for i in 0..w {
                let s = t.mid[p * w + i]; let nw = self.rule.apply(s, t.raw2[p * 2 * w + i], t.raw2[p * 2 * w + w + i]);
                fm += (s ^ nw).count_ones(); out[p * w + i] = nw;
            }
        }
        (fa, fm)
    }
    fn forward(&self, toks: &[u8], tp: &mut Tape, noise: f64, nr: &mut Rng, fl: &mut [u64]) {
        let (w, n) = (self.w, T * self.w);
        for p in 0..T { tp.xs[p * w..(p + 1) * w].copy_from_slice(self.emb.row(toks[p] as usize)) }
        for j in 0..=L {
            if noise > 0.0 { for wd in tp.xs[j * n..(j + 1) * n].iter_mut() { for b in 0..64 { if nr.f() < noise { *wd ^= 1u64 << b } } } }
            if j < L { let (a, m) = self.block(j, tp); fl[2 * j] += a as u64; fl[2 * j + 1] += m as u64 }
        }
    }
    fn logits(&self, x: &[u64], out: &mut [f64]) {
        let scale = 1.0 / (self.d as f64).sqrt();
        for c in 0..self.v {
            let hr = self.head.row(c); let mut hd = 0; for i in 0..self.w { hd += (x[i] ^ hr[i]).count_ones() }
            out[c] = (self.d as i32 - 2 * hd as i32 + self.hb[c]) as f64 * scale;
        }
    }
    /// Cross-entropy of the stream after block `lvl-1` read by the head. If `gr` is given, adds the head votes and the stream signal.
    fn head_loss(&self, tp: &mut Tape, lvl: usize, tgt: &[u8], mut gr: Option<&mut Grad>) -> f64 {
        let (w, d, n) = (self.w, self.d, T * self.w); let mut lg = [0.0; 256]; let lg = &mut lg[..self.v]; let mut tot = 0.0;
        for p in 0..T {
            let x = &tp.xs[lvl * n + p * w..lvl * n + (p + 1) * w];
            self.logits(x, lg);
            let m = lg.iter().cloned().fold(f64::MIN, f64::max); let z: f64 = lg.iter().map(|x| (x - m).exp()).sum();
            tot += m + z.ln() - lg[tgt[p] as usize];
            if let Some(gr) = gr.as_deref_mut() {
                unpack(x, &mut tp.xb[..d]); tp.tmp[..d].fill(0);
                for c in 0..self.v {
                    let e = ((((lg[c] - m).exp() / z) - (c == tgt[p] as usize) as i32 as f64) * 1024.0).round() as i32;
                    if e == 0 { continue }
                    gr[2][c] += e;
                    for (g, &x) in gr[1][c * d..(c + 1) * d].iter_mut().zip(&tp.xb[..d]) { *g += e * x }
                    for (g, &s) in tp.tmp[..d].iter_mut().zip(&self.head.s[c * d..(c + 1) * d]) { *g += e * s as i32 }
                }
                for i in 0..d { tp.g[p * d + i] += rsh(tp.tmp[i], 2) }
            }
        }
        tot
    }
    /// Boolean difference of the gate: the signal reaches an input only where flipping that input flips the output.
    #[inline]
    fn gate_back(&self, s: u64, a: u64, b: u64, g: &[i32], gs: &mut [i32], ga: &mut [i32], gb: Option<&mut [i32]>, wa: u64, wb: u64) {
        let r = self.rule;
        let (s1, s0, a1, a0, b1, b0) = (r.apply(!0, a, b), r.apply(0, a, b), r.apply(s, !0, b), r.apply(s, 0, b), r.apply(s, a, !0), r.apply(s, a, 0));
        let f = |hi: u64, lo: u64, c: usize, g: i32| if ((hi ^ lo) >> c) & 1 == 0 { 0 } else if (hi >> c) & 1 == 1 { g } else { -g };
        for c in 0..64 { gs[c] = f(s1, s0, c, g[c]); ga[c] = if (wa >> c) & 1 == 1 { f(a1, a0, c, g[c]) } else { 0 } }
        if let Some(gb) = gb { for c in 0..64 { gb[c] = if (wb >> c) & 1 == 1 { f(b1, b0, c, g[c]) } else { 0 } } }
    }
    /// Backward one block. tp.g holds the signal on the block's output stream and is replaced by the signal on its input.
    fn block_back(&self, li: usize, tp: &mut Tape, gr: &mut Grad) {
        let (w, d, ly, dh, k, n) = (self.w, self.d, &self.layers[li], self.d / H, self.rule.k(), T * self.w);
        let base = 3 + 9 * li;
        let Tape { xs, l, g, gmid, gy, gq, zq, za, z1, z2, xb, tmp } = tp; let kd = k * d;
        let (inp, t) = (&xs[li * n..(li + 1) * n], &l[li]);
        let (gw, gt) = gr.split_at_mut(base + 4); let gw = &mut gw[base..];
        for p in 0..T {
            for i in 0..w {
                let (za, zb) = z2[p * kd..(p + 1) * kd].split_at_mut(d);
                self.gate_back(t.mid[p * w + i], t.raw2[p * 2 * w + i], t.raw2[p * 2 * w + w + i], &g[p * d + i * 64..p * d + (i + 1) * 64], &mut gmid[p * d + i * 64..p * d + (i + 1) * 64],
                    &mut za[i * 64..(i + 1) * 64], if k == 2 { Some(&mut zb[i * 64..(i + 1) * 64]) } else { None }, t.win2[p * 2 * w + i], t.win2[p * 2 * w + w + i]);
            }
            ly.m2.back(&z2[p * kd..(p + 1) * kd], tmp);
            let zp = &mut z1[p * 4 * d..(p + 1) * 4 * d];
            for r in 0..4 * d { zp[r] = if bit(&t.hwin[p * 4 * w..], r) { tmp[r] } else { 0 } }
            ly.m1.back(zp, tmp);
            for i in 0..d { gmid[p * d + i] = (gmid[p * d + i] + tmp[i]).clamp(-GC, GC) }
        }
        for p in 0..T {
            for i in 0..w {
                let (za, zb) = za[p * kd..(p + 1) * kd].split_at_mut(d);
                self.gate_back(inp[p * w + i], t.raw1[p * 2 * w + i], t.raw1[p * 2 * w + w + i], &gmid[p * d + i * 64..p * d + (i + 1) * 64], &mut g[p * d + i * 64..p * d + (i + 1) * 64],
                    &mut za[i * 64..(i + 1) * 64], if k == 2 { Some(&mut zb[i * 64..(i + 1) * 64]) } else { None }, t.win1[p * 2 * w + i], t.win1[p * 2 * w + w + i]);
            }
            ly.ao.back(&za[p * kd..(p + 1) * kd], tmp);
            gy[p * d..(p + 1) * d].copy_from_slice(&tmp[..d]);
        }
        // attention: selected values receive the output signal; near-threshold scores receive (signal . value)
        gq.fill(0); let ga = &mut gt[4];
        for p in 0..T {
            for h in 0..H {
                let (sel, near) = (t.sel[p * H + h], t.near[p * H + h]);
                let gyh = &gy[p * d + h * dh..p * d + (h + 1) * dh];
                let qh = self.part(&t.q[p * 3 * w..(p + 1) * 3 * w], 0, h);
                for j in 0..=p {
                    let (s, nr) = ((sel >> j) & 1 == 1, (near >> j) & 1 == 1);
                    if !s && !nr { continue }
                    let qj = &t.q[j * 3 * w..(j + 1) * 3 * w];
                    if s { for (a, &b) in gq[j * 3 * d + 2 * d + h * dh..][..dh].iter_mut().zip(gyh) { *a += b } }
                    if nr {
                        let (vj, kj) = (self.part(qj, 2, h), self.part(qj, 1, h));
                        let mut ds = 0; for c in 0..dh { ds += if (vj >> c) & 1 == 1 { gyh[c] } else { -gyh[c] } }
                        let ds = rsh(ds, 3); if ds == 0 { continue }
                        for c in 0..dh {
                            gq[p * 3 * d + h * dh + c] += if (kj >> c) & 1 == 1 { ds } else { -ds };
                            gq[j * 3 * d + d + h * dh + c] += if (qh >> c) & 1 == 1 { ds } else { -ds };
                        }
                        ga[H + h * T + (p - j)] += ds; ga[h] -= ds;
                    }
                }
            }
        }
        for p in 0..T {
            let z = &mut zq[p * 3 * d..(p + 1) * 3 * d]; let mut any = false;
            for r in 0..3 * d { z[r] = if bit(&t.qwin[p * 3 * w..], r) { gq[p * 3 * d + r].clamp(-GC, GC) } else { 0 }; any |= z[r] != 0 }
            if !any { continue }
            ly.qkv.back(z, tmp);
            for i in 0..d { g[p * d + i] = (g[p * d + i] + tmp[i]).clamp(-GC, GC) }
        }
        ly.qkv.votes(inp, zq, &mut gw[0], &mut gt[0], xb);
        ly.ao.votes(&t.y, &za[..T * kd], &mut gw[1], &mut gt[1], xb);
        ly.m1.votes(&t.mid, z1, &mut gw[2], &mut gt[2], xb);
        ly.m2.votes(&t.h, &z2[..T * kd], &mut gw[3], &mut gt[3], xb);
    }
    /// loc: 0 = one loss at the top, 1 = also a head loss after every block, 2 = each block trained only by its own head loss.
    fn train_seq(&self, toks: &[u8], tp: &mut Tape, gr: &mut Grad, loc: usize) -> f64 {
        let mut fl = [0u64; 2 * L]; let d = self.d;
        self.forward(toks, tp, 0.0, &mut Rng(0), &mut fl);
        tp.g.fill(0); let mut loss = 0.0;
        for l in (0..L).rev() {
            if l == L - 1 || loc > 0 { let x = self.head_loss(tp, l + 1, &toks[1..], Some(gr)); if l == L - 1 { loss = x } }
            self.block_back(l, tp, gr);
            if loc == 2 && l > 0 { tp.g.fill(0) }
        }
        for p in 0..T { let c = toks[p] as usize; for i in 0..d { gr[0][c * d + i] += tp.g[p * d + i] } }
        loss
    }
    fn bits(&mut self, id: usize) -> Option<&mut BitT> {
        match id { 0 => Some(&mut self.emb), 1 => Some(&mut self.head), 2 => None, _ => { let ly = &mut self.layers[(id - 3) / 9]; match (id - 3) % 9 { 0 => Some(&mut ly.qkv.b), 1 => Some(&mut ly.ao.b), 2 => Some(&mut ly.m1.b), 3 => Some(&mut ly.m2.b), _ => None } } }
    }
    fn ints(&mut self, id: usize) -> &mut Vec<i32> {
        if id == 2 { return &mut self.hb }
        let ly = &mut self.layers[(id - 3) / 9];
        match (id - 3) % 9 { 4 => &mut ly.qkv.th, 5 => &mut ly.ao.th, 6 => &mut ly.m1.th, 7 => &mut ly.m2.th, _ => &mut ly.att }
    }
}

fn main() {
    let kv: HashMap<String, String> = env::args().skip(1).filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
    let s = |k: &str, d: &str| kv.get(k).cloned().unwrap_or(d.to_string());
    let f = |k: &str, d: f64| kv.get(k).map(|v| v.parse().unwrap()).unwrap_or(d);
    let rule_s = s("rule", "gate");
    let rule = match rule_s.as_str() { "gate" => Rule::Gate, "tog" => Rule::Tog, "latch" => Rule::Latch, "maj" => Rule::Maj, "xor" => Rule::Xor, _ => Rule::Over };
    let (seed, d, steps, threads, bsz) = (f("seed", 0.0) as u64, f("d", 128.0) as usize, f("steps", 1600.0) as usize, f("threads", 8.0) as usize, f("bsz", 32.0) as usize);
    let (r0, rb, wmul, dec, loc, ev, rend) = (f("r0", 1e-3), f("rb", 0.02), f("wmul", 3.0), f("dec", 4.0) as u32, f("loc", 0.0) as usize, f("ev", 100.0) as usize, f("rend", 0.05));
    let outdir = s("out", "runs"); let method = s("name", ["bool", "boolaux", "boollocal"][loc]);
    assert!(d % 64 == 0 && d / H <= 64 && 64 % (d / H) == 0);

    let text = fs::read("input.txt").unwrap();
    let mut chars: Vec<u8> = text.clone(); chars.sort(); chars.dedup();
    let data: Vec<u8> = text.iter().map(|c| chars.binary_search(c).unwrap() as u8).collect();
    let v = chars.len(); let (tr, va) = data.split_at(data.len() * 9 / 10);
    let mut rng = Rng(seed.wrapping_mul(7919) + 1);
    let mut m = Model::new(d, v, rule, wmul, f("pinit", 0.0) as usize, &mut rng);
    let mut vr = Rng(1234); let nval = 256;
    let val: Vec<usize> = (0..nval).map(|_| vr.below(va.len() - T - 1)).collect();
    let mut acc = m.grad(); let ntens = acc.len();
    let mut tapes: Vec<Tape> = (0..threads).map(|_| m.tape()).collect();
    let mut grads: Vec<Grad> = (0..threads).map(|_| m.grad()).collect();

    let (mut st_log, mut train, mut vals, mut secs_at, mut flips_out) = (vec![], vec![], vec![], vec![], vec![]);
    let (t0, mut run, mut nrun, mut nflip, mut train_secs, mut par_secs) = (Instant::now(), 0.0, 0usize, 0u64, 0.0, 0.0);
    let write = |st: &Vec<usize>, train: &Vec<f64>, vals: &Vec<f64>, secs_at: &Vec<f64>, flips: &Vec<f64>, extra: &str, done: bool| {
        let js = |x: &Vec<f64>| format!("[{}]", x.iter().map(|v| if v.is_nan() { "null".to_string() } else { format!("{:.5}", v) }).collect::<Vec<_>>().join(","));
        let o = format!("{{\"rep\":\"binwa\",\"rule\":\"{}\",\"seed\":{},\"d\":{},\"method\":\"{}\",\"steps\":{:?},\"train\":{},\"val\":{},\"secs_at\":{},\"flips\":{},\"levels\":2,\"done\":{}{}}}",
            rule_s, seed, d, method, st, js(train), js(vals), js(secs_at), js(flips), done, extra);
        fs::create_dir_all(&outdir).unwrap(); let p = format!("{}/binwa_{}_{}_{}_{}.json", outdir, rule_s, d, seed, method);
        fs::write(format!("{p}.tmp"), o).unwrap(); fs::rename(format!("{p}.tmp"), p).unwrap();
    };
    let evalv = |m: &Model, tapes: &mut Vec<Tape>, noise: f64| -> (f64, Vec<f64>) {
        let chunk = (nval + threads - 1) / threads;
        let res: Vec<(f64, [u64; 2 * L])> = std::thread::scope(|sc| {
            let hs: Vec<_> = tapes.iter_mut().zip(val.chunks(chunk)).enumerate().map(|(ti, (tp, part))| sc.spawn(move || {
                let (mut tot, mut fl, mut nr) = (0.0, [0u64; 2 * L], Rng(7 + ti as u64));
                for &st in part { let toks = &va[st..st + T + 1]; m.forward(toks, tp, noise, &mut nr, &mut fl); tot += m.head_loss(tp, L, &toks[1..], None) }
                (tot, fl)
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let nt = (nval * T) as f64;
        (res.iter().map(|r| r.0).sum::<f64>() / nt, (0..2 * L).map(|i| res.iter().map(|r| r.1[i]).sum::<u64>() as f64 / (nt * m.d as f64)).collect())
    };
    for step in 0..=steps {
        if step % ev == 0 || step == steps {
            let (vl, fl) = evalv(&m, &mut tapes, 0.0);
            st_log.push(step); train.push(if nrun > 0 { run / nrun as f64 } else { f64::NAN }); vals.push(vl); secs_at.push(t0.elapsed().as_secs_f64()); flips_out = fl;
            eprintln!("step {step} {:.0}s train {:.4} val {:.4} flips/step {:.0}", t0.elapsed().as_secs_f64(), train[train.len() - 1], vl, nflip as f64 / nrun.max(1) as f64);
            run = 0.0; nrun = 0; nflip = 0;
            write(&st_log, &train, &vals, &secs_at, &flips_out, "", false);
            if step == steps { break }
        }
        let ts = Instant::now();
        let starts: Vec<usize> = (0..bsz).map(|_| rng.below(tr.len() - T - 1)).collect();
        let chunk = (bsz + threads - 1) / threads; let mr = &m;
        let loss: f64 = std::thread::scope(|sc| {
            let hs: Vec<_> = tapes.iter_mut().zip(grads.iter_mut()).zip(starts.chunks(chunk)).map(|((tp, gr), part)| sc.spawn(move || {
                for g in gr.iter_mut() { g.fill(0) }
                part.iter().map(|&st| mr.train_seq(&tr[st..st + T + 1], tp, gr, loc)).sum::<f64>()
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        run += loss / (bsz * T) as f64; nrun += 1; par_secs += ts.elapsed().as_secs_f64();
        // Boolean optimizer: accumulate votes with decay; the strongest votes against a bit flip it and reset its counter.
        let prog = step as f64 / steps as f64; let sched = rend + (1.0 - rend) * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        let nused = starts.chunks(chunk).count();
        for id in 0..ntens {
            let a = &mut acc[id];
            for x in a.iter_mut() { *x -= *x >> dec }
            for g in &grads[..nused] { for (x, &y) in a.iter_mut().zip(&g[id]) { *x = x.wrapping_add(y) } }
            if let Some(b) = m.bits(id) {
                let k = ((a.len() as f64 * r0 * sched).ceil() as usize).max(1);
                let sub = if a.len() > 1 << 14 { 8 } else { 1 }; let k = (k / sub).max(1); // threshold from a subsample of the votes
                let mut sc: Vec<i32> = a.iter().zip(&b.s).step_by(sub).map(|(&x, &s)| if s > 0 { x } else { x.saturating_neg() }).filter(|&x| x > 0).collect();
                if sc.is_empty() { continue }
                let tau = if sc.len() > k { let i = sc.len() - k; *sc.select_nth_unstable(i).1 } else { 1 };
                for i in 0..a.len() { let x = if b.s[i] > 0 { a[i] } else { a[i].saturating_neg() }; if x >= tau { b.flip(i); a[i] = 0; nflip += 1 } }
            } else {
                let k = ((a.len() as f64 * rb * sched).ceil() as usize).max(1);
                let mut sc: Vec<i32> = a.iter().map(|x| x.saturating_abs()).filter(|&x| x > 0).collect();
                if sc.is_empty() { continue }
                let tau = if sc.len() > k { let i = sc.len() - k; *sc.select_nth_unstable(i).1 } else { 1 };
                let t = m.ints(id);
                for i in 0..a.len() { if a[i].saturating_abs() >= tau { t[i] -= a[i].signum(); a[i] = 0 } }
            }
        }
        train_secs += ts.elapsed().as_secs_f64();
    }
    let ps = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2];
    let nl: Vec<f64> = ps.iter().map(|&p| evalv(&m, &mut tapes, p).0).collect();
    // inference speed: forward only, one thread
    let ti = Instant::now(); let mut fl = [0u64; 2 * L]; let reps = 200;
    for i in 0..reps { let st = val[i % nval]; m.forward(&va[st..st + T + 1], &mut tapes[0], 0.0, &mut Rng(0), &mut fl) }
    let us_tok = ti.elapsed().as_secs_f64() * 1e6 / (reps * T) as f64;
    let mut ctx: Vec<u8> = va[..T + 1].to_vec(); let mut sr = Rng(99); let mut sample = String::new(); let mut lg = vec![0.0; v];
    for _ in 0..300 {
        let n = ctx.len(); m.forward(&ctx[n - T..], &mut tapes[0], 0.0, &mut Rng(0), &mut fl);
        m.logits(&tapes[0].xs[L * T * m.w + (T - 1) * m.w..], &mut lg);
        let mx = lg.iter().cloned().fold(f64::MIN, f64::max); let pr: Vec<f64> = lg.iter().map(|x| (x - mx).exp()).collect();
        let mut x = sr.f() * pr.iter().sum::<f64>(); let mut c = 0; while c + 1 < v && x >= pr[c] { x -= pr[c]; c += 1 }
        ctx.push(c as u8); sample.push(chars[c] as char);
    }
    let esc: String = sample.chars().map(|c| match c { '"' => "\\\"".to_string(), '\\' => "\\\\".to_string(), '\n' => "\\n".to_string(), c => c.to_string() }).collect();
    let extra = format!(",\"noise_p\":{:?},\"noise_loss\":{:?},\"sample\":\"{}\",\"secs\":{:.1},\"ms_step\":{:.2},\"us_tok\":{:.2},\"threads\":{}", ps, nl, esc, t0.elapsed().as_secs_f64(), train_secs * 1e3 / steps as f64, us_tok, threads);
    write(&st_log, &train, &vals, &secs_at, &flips_out, &extra, true);
    eprintln!("parallel ms/step {:.2}", par_secs * 1e3 / steps as f64);
    eprintln!("ms/step {:.2}  forward us/token {:.2}", train_secs * 1e3 / steps as f64, us_tok);
}
