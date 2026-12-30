//! Fully binary transformer trained with Boolean-logic backpropagation.
//! Forward: bit-packed weights and activations, XOR + popcount, integer thresholds.
//! Backward: integer signals; each weight bit accumulates integer flip votes and flips when the votes win.
//! No latent floating-point weights. The terminal softmax, loss and optional
//! data-driven initialization and gate-fitting statistics use floating point.
use std::{collections::HashMap, env, fs, time::Instant};
mod bitserial;
mod lookup_votes;
mod discrete;
mod packed;
mod embedding;
mod checkpoint;
mod majority;
mod head;
mod local_code;
mod context_probe;
mod optimizer;
mod eggroll;
mod joint;
mod pieces;
mod pair_init;
mod tree_head;
mod unary_init;
mod gate_fit;
mod frozen_gates;
mod gated_decode;
mod block_search;
mod projection_cache;
mod residual_fit;
mod context_vocab;
mod context_score;
mod lexical_skip;
mod soft_targets;
mod routing;
mod repeated_piece;
mod distill;
mod prose;
mod prose_codec;
mod lexical;
mod context_codec;
mod ordinal_codec;
mod fp4_inference;
mod gpu;

use fearless_simd::{dispatch, Level};

const L: usize = envn(option_env!("BL"), 4);
const fn envn(v: Option<&str>, def: usize) -> usize { match v { Some(s) => { let b = s.as_bytes(); let (mut i, mut n) = (0, 0); while i < b.len() { n = n * 10 + (b[i] - b'0') as usize; i += 1 } n }, None => def } }
const H: usize = envn(option_env!("BH"), 4);
const MH: usize = envn(option_env!("BMH"), 4);
const T: usize = envn(option_env!("BT"), 32);
const GC: i32 = 1 << 14; // clamp for backward signals

const SPLITMIX_STEP: u64 = 0x9E3779B97F4A7C15;
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(SPLITMIX_STEP);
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
struct BitT { rows: usize, wi: usize, w: Vec<u64>, s: Vec<i8>, m: Vec<u64>, nz: Vec<i32> }
impl BitT {
    fn new(rows: usize, wi: usize, rng: &mut Rng) -> BitT {
        let w: Vec<u64> = (0..rows * wi).map(|_| rng.next()).collect();
        let s = (0..rows * wi * 64).map(|i| if (w[i >> 6] >> (i & 63)) & 1 == 1 { 1 } else { -1 }).collect();
        BitT { rows, wi, w, s, m: Vec::new(), nz: Vec::new() }
    }
    fn nb(&self) -> usize { self.wi * 64 }
    fn row(&self, r: usize) -> &[u64] { &self.w[r * self.wi..(r + 1) * self.wi] }
    fn flip(&mut self, i: usize) { self.w[i >> 6] ^= 1u64 << (i & 63); self.s[i] = -self.s[i] }
    /// Second bit plane: a mask bit per weight, so a weight is +1, -1 or absent.
    fn sparsify(&mut self, p: f64, rng: &mut Rng) {
        let nb = self.nb(); self.m = vec![0; self.w.len()]; self.nz = vec![0; self.rows];
        for i in 0..self.s.len() { if rng.f() < p { self.m[i >> 6] |= 1u64 << (i & 63); self.nz[i / nb] += 1 } else { self.s[i] = 0 } }
    }
    /// Move a masked weight one step: present -> absent, absent -> present with the given sign.
    fn step(&mut self, i: usize, pos: bool) {
        let (wd, bt, r) = (i >> 6, 1u64 << (i & 63), i / self.nb());
        if self.s[i] != 0 { self.m[wd] &= !bt; self.s[i] = 0; self.nz[r] -= 1 }
        else { self.m[wd] |= bt; self.nz[r] += 1; if pos { self.w[wd] |= bt; self.s[i] = 1 } else { self.w[wd] &= !bt; self.s[i] = -1 } }
    }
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
    if wi == 1 {
        for (dst, &row) in out.iter_mut().zip(w) {
            *dst = (x[0] ^ row).count_ones();
        }
    } else if wi == 2 {
        let xv = _mm256_setr_epi64x(x[0] as i64, x[1] as i64, x[0] as i64, x[1] as i64);
        for k in 0..32 {
            let c = pc256(_mm256_xor_si256(xv, _mm256_loadu_si256(w.as_ptr().add(4 * k) as *const __m256i)));
            let s = _mm256_add_epi64(c, _mm256_unpackhi_epi64(c, c));
            out[2 * k] = _mm256_extract_epi64(s, 0) as u32; out[2 * k + 1] = _mm256_extract_epi64(s, 2) as u32;
        }
    } else if wi == 32 {
        // Eight 256-bit XORs per 2,048-bit row. Each byte sum is at
        // most 64, so reduce to 64-bit lanes only once per row.
        let lut = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
        let mask = _mm256_set1_epi8(15);
        for (dst,row) in out.iter_mut().zip(w.chunks_exact(32)) {
            let mut sum = _mm256_setzero_si256();
            for j in (0..32).step_by(4) {
                let v = _mm256_xor_si256(_mm256_loadu_si256(x.as_ptr().add(j).cast()), _mm256_loadu_si256(row.as_ptr().add(j).cast()));
                let low = _mm256_shuffle_epi8(lut, _mm256_and_si256(v, mask));
                let high = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
                sum = _mm256_add_epi8(sum, _mm256_add_epi8(low, high));
            }
            let lanes = _mm256_sad_epu8(sum, _mm256_setzero_si256());
            let pair = _mm_add_epi64(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
            *dst = (_mm_extract_epi64(pair, 0) + _mm_extract_epi64(pair, 1)) as u32;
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
thread_local! { static A16: std::cell::RefCell<Vec<i16>> = std::cell::RefCell::new(Vec::new()); static X16: std::cell::RefCell<Vec<i16>> = std::cell::RefCell::new(Vec::new()); }
static ZS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ZB: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Unbiased sparsification: entries below tau = zs * mean|z| are kept with probability |z|/tau and set to +-tau.
fn sparsify(z: &[i32], zs: i64) -> Vec<i32> {
    let (mut sm, mut n) = (0i64, 0i64); for &v in z { sm += v.abs() as i64; n += (v != 0) as i64 }
    if n == 0 { return z.to_vec() }
    let tau = (zs * sm / n).clamp(1, 16000); let mut st = (sm as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1;
    z.iter().map(|&v| { let a = v.abs() as i64; if a == 0 || a >= tau { v } else { st ^= st << 13; st ^= st >> 7; st ^= st << 17; if ((st >> 11) % tau as u64) < a as u64 { tau as i32 * v.signum() } else { 0 } } }).collect()
}
static NZ: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// Deferred votes: each thread records a layer's inputs and signals; the votes are then summed row by row straight into the vote counters.
#[derive(Default)]
struct Rec { x: Vec<i8>, packed_x: Vec<u64>, z: Vec<i16> }
thread_local! { static RECS: std::cell::RefCell<HashMap<usize, Rec>> = std::cell::RefCell::new(HashMap::new()); }
fn take_recs() -> HashMap<usize, Rec> { RECS.with(|m| std::mem::take(&mut *m.borrow_mut())) }
/// acc[r] = decay(acc[r]) + sum over recorded tokens of z(token, r) * x(token). Returns the threshold votes (sum of z per row).
fn row_votes(recs: &[&Rec], rows: usize, nb: usize, acc: &mut [i32], dec: u32, threads: usize) -> Vec<i32> {
    let zs: Vec<&[i16]> = recs.iter().flat_map(|r| r.z.chunks_exact(rows)).collect();
    if VOTE_KERNEL.load(std::sync::atomic::Ordering::Relaxed) == 3 {
        let packed: Vec<_> = recs.iter().flat_map(|r| r.packed_x.chunks_exact(nb / 64)).collect();
        let inputs = lookup_votes::Inputs::new(&packed, nb);
        let per = rows.div_ceil(threads.max(1));
        return std::thread::scope(|scope| {
            let jobs: Vec<_> = acc.chunks_mut(per * nb).enumerate().map(|(chunk, votes)| {
                let (inputs, zs) = (&inputs, &zs);
                scope.spawn(move || inputs.accumulate(zs, chunk * per, votes, dec))
            }).collect();
            jobs.into_iter().flat_map(|job| job.join().unwrap()).collect()
        });
    }
    let xs: Vec<&[i8]> = recs.iter().flat_map(|r| r.x.chunks_exact(nb)).collect();
    let nt = xs.len();
    if VOTE_KERNEL.load(std::sync::atomic::Ordering::Relaxed) == 1 {
        return bitserial_votes(&xs, &zs, rows, nb, acc, dec, threads);
    }
    let per = rows.div_ceil(threads.max(1)).max(1);
    let work = |row0: usize, ac: &mut [i32]| -> Vec<i32> {
        let n = ac.len() / nb; let mut th = vec![0i32; n]; let mut a = vec![0i16; nb]; let mut zt = vec![0i16; 16 * nt];
        for r0 in (0..n).step_by(16) {
            let bl = 16.min(n - r0);
            for (t, z) in zs.iter().enumerate() { for (b, &v) in z[row0 + r0..row0 + r0 + bl].iter().enumerate() { zt[b * nt + t] = v } }
            for b in 0..bl {
                let g = &mut ac[(r0 + b) * nb..(r0 + b + 1) * nb]; for x in g.iter_mut() { *x -= *x >> dec }
                let (mut bud, mut ts, mut np, mut ps, mut pz) = (0i32, 0i32, 0usize, [xs[0]; 4], [0i16; 4]);
                for (t, &zr) in zt[b * nt..(b + 1) * nt].iter().enumerate() {
                    if zr == 0 { continue } let zr = zr as i32;
                    ts += zr; let az = zr.abs();
                    if az > 8000 { for (g, &m) in g.iter_mut().zip(xs[t]) { *g = g.wrapping_add(zr * m as i32) } continue }
                    ps[np] = xs[t]; pz[np] = zr as i16; np += 1;
                    if np == 4 { let s: i32 = pz.iter().map(|z| z.abs() as i32).sum(); if bud + s > 32767 { unsafe { flush16(&mut a, g) } bud = 0 } bud += s; unsafe { sign_acc8x4(&mut a, ps, pz) } np = 0 }
                }
                if np > 0 { for q in np..4 { pz[q] = 0 } let s: i32 = pz.iter().map(|z| z.abs() as i32).sum(); if bud + s > 32767 { unsafe { flush16(&mut a, g) } bud = 0 } bud += s; unsafe { sign_acc8x4(&mut a, ps, pz) } }
                if bud > 0 { unsafe { flush16(&mut a, g) } }
                th[r0 + b] = ts;
            }
        }
        th
    };
    if nt == 0 { for x in acc.iter_mut() { *x -= *x >> dec } return vec![0; rows] }
    std::thread::scope(|sc| { let hs: Vec<_> = acc.chunks_mut(per * nb).enumerate().map(|(ci, ac)| { let work = &work; sc.spawn(move || work(ci * per, ac)) }).collect(); hs.into_iter().flat_map(|h| h.join().unwrap()).collect() })
}
static TM: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
struct Tm(usize, Instant);
impl Drop for Tm { fn drop(&mut self) { TM[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); } }
static HZ: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
static FAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
static VOTE_KERNEL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MARGIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LOCAL_CODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
static EXACT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

fn bitserial_votes(xs: &[&[i8]], zs: &[&[i16]], rows: usize, nb: usize, acc: &mut [i32], dec: u32, threads: usize) -> Vec<i32> {
    let packed = bitserial::pack_sign_columns(xs, nb);
    let words = xs.len().div_ceil(64);
    let per = rows.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = acc.chunks_mut(per * nb).enumerate().map(|(chunk, ac)| {
            let packed = &packed;
            scope.spawn(move || {
                dispatch!(Level::new(), simd => {
                    let mut thresholds = Vec::with_capacity(ac.len() / nb);
                    for (row, votes) in ac.chunks_exact_mut(nb).enumerate() {
                        let coefficients = bitserial::Planes::new(zs.iter().map(|z| z[chunk * per + row]), xs.len());
                        for (column, vote) in votes.iter_mut().enumerate() {
                            let update = coefficients.dot_simd(simd, &packed[column * words..(column + 1) * words]);
                            *vote = (*vote - (*vote >> dec)).wrapping_add(update);
                        }
                        thresholds.push(coefficients.sum());
                    }
                    thresholds
                })
            })
        }).collect();
        jobs.into_iter().flat_map(|job| job.join().unwrap()).collect()
    })
}
/// Accumulate four signed input rows in parallel lanes.
#[target_feature(enable = "avx2")]
unsafe fn sign_acc8x4(acc: &mut [i16], sg: [&[i8]; 4], z: [i16; 4]) {
    let zv = [_mm256_set1_epi16(z[0]), _mm256_set1_epi16(z[1]), _mm256_set1_epi16(z[2]), _mm256_set1_epi16(z[3])];
    for j in (0..acc.len()).step_by(16) {
        let p = acc.as_mut_ptr().add(j) as *mut __m256i; let mut v = _mm256_loadu_si256(p);
        for q in 0..4 { v = _mm256_add_epi16(v, _mm256_sign_epi16(zv[q], _mm256_cvtepi8_epi16(_mm_loadu_si128(sg[q].as_ptr().add(j) as *const __m128i)))) }
        _mm256_storeu_si256(p, v);
    }
}
#[target_feature(enable = "avx2")]
unsafe fn flush16(acc: &mut [i16], out: &mut [i32]) {
    for j in (0..acc.len()).step_by(8) {
        let o = out.as_mut_ptr().add(j) as *mut __m256i;
        _mm256_storeu_si256(o, _mm256_add_epi32(_mm256_loadu_si256(o), _mm256_cvtepi16_epi32(_mm_loadu_si128(acc.as_ptr().add(j) as *const __m128i))));
    }
    acc.fill(0);
}
static EVL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(L);
static LSC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FF0000000000000);
static GSG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TERN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FF0000000000000);
static HX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DBG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GS: [std::sync::atomic::AtomicU64; 48] = [const { std::sync::atomic::AtomicU64::new(0) }; 48];
static DR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ZQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FAND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
/// Each block of 64 rows reads a window of b.wi consecutive input words (wrapping) out of xin; dense when b.wi == xin.
struct Lin { b: BitT, th: Vec<i32>, wnd: i32, sh: u32, xin: usize }
impl Lin {
    fn new(wi: usize, rows: usize, wmul: f64, rng: &mut Rng) -> Lin {
        let xin = wi; let fd = FAND.load(std::sync::atomic::Ordering::Relaxed); let wi = (xin / fd).max(1); let rows_eff = rows * wi / xin;
        let dens = f64::from_bits(TERN.load(std::sync::atomic::Ordering::Relaxed)); let mut b = BitT::new(rows, wi, rng); if dens < 1.0 { b.sparsify(dens, rng) }
        Lin { b, th: vec![0; rows], wnd: (wmul * ((wi * 64) as f64 * dens).sqrt()).round() as i32, sh: ((rows_eff.max(1) as f64).log2() / 2.0).round() as u32, xin }
    }
    /// out bit r = [ sum_i w_ri x_i + th_r >= 0 ]; win bit r = pre-activation is within the backward window.
    #[inline]
    fn apply(&self, x: &[u64], out: &mut [u64], win: &mut [u64]) {
        let (wi, nb, xin) = (self.b.wi, self.b.nb() as i32, self.xin);
        let x = &x[..xin];
        for (c, (((o, wn), wc), tc)) in out.iter_mut().zip(win.iter_mut()).zip(self.b.w.chunks_exact(64 * wi)).zip(self.th.chunks_exact(64)).enumerate() {
            let mut hds = [0u32; 64]; let mut xw = [0u64; 64];
            let xs: &[u64] = if wi == xin { x } else { let st = (c * wi) % xin; for j in 0..wi { xw[j] = x[(st + j) % xin] } &xw[..wi] };
            if self.b.m.is_empty() { unsafe { hd64(xs, wc, wi, &mut hds) } }
            else { let mc = &self.b.m[c * 64 * wi..(c + 1) * 64 * wi]; for k in 0..64 { let mut hd = 0u32; for j in 0..wi { hd += ((xs[j] ^ wc[k * wi + j]) & mc[k * wi + j]).count_ones() } hds[k] = hd } }
            if self.b.m.is_empty() {
                (*o, *wn) = packed::thresholds(&hds, tc, nb, self.wnd);
                continue;
            }
            let nzr = &self.b.nz[c * 64..(c + 1) * 64];
            let (mut ob, mut wb) = (0u64, 0u64);
            for k in 0..64 {
                let pre = nzr[k] - 2 * hds[k] as i32 + tc[k];
                ob |= ((pre >= 0) as u64) << k; wb |= ((pre.abs() <= self.wnd) as u64) << k;
            }
            *o = ob; *wn = wb;
        }
    }
    fn apply_cached(&self, inputs: &[u64], outputs: &mut [u64], wins: &mut [u64], cache: &mut Option<projection_cache::Cache>) {
        match cache {
            Some(cache) => cache.apply(self, inputs, outputs, wins),
            None => self.apply_window(inputs, outputs, wins),
        }
    }
    /// Reuse each tile of dense weight rows across a window of input tokens.
    fn apply_window(&self, inputs: &[u64], outputs: &mut [u64], wins: &mut [u64]) {
        let (wi, stride) = (self.xin, self.b.rows / 64);
        let tokens = inputs.len() / wi;
        if wi < 8 || self.b.wi != wi || !self.b.m.is_empty() || tokens < 4 {
            for ((x, y), window) in inputs.chunks_exact(wi).zip(outputs.chunks_exact_mut(stride)).zip(wins.chunks_exact_mut(stride)) {
                self.apply(x, y, window);
            }
            return;
        }
        for (c, (weights, thresholds)) in self.b.w.chunks_exact(64 * wi).zip(self.th.chunks_exact(64)).enumerate() {
            for (p, x) in inputs.chunks_exact(wi).enumerate() {
                let mut distances = [0; 64];
                unsafe { hd64(x, weights, wi, &mut distances) }
                let idx = p * stride + c;
                (outputs[idx], wins[idx]) = packed::thresholds(&distances, thresholds, (64 * wi) as i32, self.wnd);
            }
        }
    }
    /// z = signal at each output's pre-activation. Writes the input signal to `gin`.
    fn back(&self, z: &[i32], gin: &mut [i32]) {
        let zs = ZB.load(std::sync::atomic::Ordering::Relaxed) as i64; let zbuf;
        let z = if zs > 1 { zbuf = sparsify(&z[..self.b.rows], zs); &zbuf[..] } else { z };
        let (nb, xnb) = (self.b.nb(), self.xin * 64); let gin = &mut gin[..xnb];
        gin.fill(0);
        if nb == xnb && nb % 16 == 0 && FAST.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            A16.with(|a| { let mut a = a.borrow_mut(); a.clear(); a.resize(nb, 0); let mut bud = 0i32;
                let (mut np, mut ps, mut pz) = (0usize, [&self.b.s[..nb]; 4], [0i16; 4]);
                for r in 0..self.b.rows {
                    let zr = z[r]; if zr == 0 { continue }
                    let sr = &self.b.s[r * nb..(r + 1) * nb]; let az = zr.abs();
                    if az > 8000 { for (g, &s) in gin.iter_mut().zip(sr) { *g += zr * s as i32 } continue }
                    ps[np] = sr; pz[np] = zr as i16; np += 1;
                    if np == 4 { let s: i32 = pz.iter().map(|z| z.abs() as i32).sum(); if bud + s > 32767 { unsafe { flush16(&mut a, gin) } bud = 0 } bud += s; unsafe { sign_acc8x4(&mut a, ps, pz) } np = 0 }
                }
                if np > 0 { for q in np..4 { pz[q] = 0 } let s: i32 = pz.iter().map(|z| z.abs() as i32).sum(); if bud + s > 32767 { unsafe { flush16(&mut a, gin) } bud = 0 } bud += s; unsafe { sign_acc8x4(&mut a, ps, pz) } }
                if bud > 0 { unsafe { flush16(&mut a, gin) } }
            });
            for g in gin.iter_mut() { *g = rsh(*g, self.sh).clamp(-GC, GC) }
            return
        }
        for r in 0..self.b.rows {
            let zr = z[r]; if zr == 0 { continue }
            let sr = &self.b.s[r * nb..(r + 1) * nb]; let st = ((r / 64) * self.b.wi % self.xin) * 64; let first = nb.min(xnb - st);
            for (g, &s) in gin[st..st + first].iter_mut().zip(&sr[..first]) { *g += zr * s as i32 }
            for (g, &s) in gin[..nb - first].iter_mut().zip(&sr[first..]) { *g += zr * s as i32 }
        }
        for g in gin.iter_mut() { *g = rsh(*g, self.sh).clamp(-GC, GC) }
    }
}
impl Lin {
    /// `back` for np tokens at once (z stride = rows, gin stride = input bits), cache-blocked over weight rows.
    fn back_batch(&self, z: &[i32], np: usize, gin: &mut [i32]) {
        let _t = Tm(1, Instant::now());
        if DBG.load(std::sync::atomic::Ordering::Relaxed) > 2 { for &v in &z[..np * self.b.rows] { let a = v.unsigned_abs(); let b = if a == 0 { 0 } else { (32 - a.leading_zeros()) as usize }; HZ[b.min(15)].fetch_add(1, std::sync::atomic::Ordering::Relaxed); } }
        let (nb, xnb, rows) = (self.b.nb(), self.xin * 64, self.b.rows);
        if !(nb == xnb && nb % 16 == 0 && FAST.load(std::sync::atomic::Ordering::Relaxed) > 0 && ZB.load(std::sync::atomic::Ordering::Relaxed) <= 1) {
            for p in 0..np { self.back(&z[p * rows..(p + 1) * rows], &mut gin[p * xnb..(p + 1) * xnb]) } return
        }
        let gin = &mut gin[..np * nb]; gin.fill(0); let rb = (65536 / nb).max(16);
        A16.with(|a| { let mut a = a.borrow_mut(); a.clear(); a.resize(np * nb, 0); let mut bud = [0i32; T];
            for r0 in (0..rows).step_by(rb) {
                let r1 = (r0 + rb).min(rows);
                for p in 0..np {
                    let (a, g) = (&mut a[p * nb..(p + 1) * nb], &mut gin[p * nb..(p + 1) * nb]);
                    let (mut n4, mut ps, mut pz) = (0usize, [&self.b.s[..nb]; 4], [0i16; 4]);
                    for r in r0..r1 {
                        let zr = z[p * rows + r]; if zr == 0 { continue }
                        let sr = &self.b.s[r * nb..(r + 1) * nb];
                        if zr.abs() > 8000 { for (g, &s) in g.iter_mut().zip(sr) { *g += zr * s as i32 } continue }
                        ps[n4] = sr; pz[n4] = zr as i16; n4 += 1;
                        if n4 == 4 { let s: i32 = pz.iter().map(|z| z.abs() as i32).sum(); if bud[p] + s > 32767 { unsafe { flush16(a, g) } bud[p] = 0 } bud[p] += s; unsafe { sign_acc8x4(a, ps, pz) } n4 = 0 }
                    }
                    if n4 > 0 { for q in n4..4 { pz[q] = 0 } let s: i32 = pz.iter().map(|z| z.abs() as i32).sum(); if bud[p] + s > 32767 { unsafe { flush16(a, g) } bud[p] = 0 } bud[p] += s; unsafe { sign_acc8x4(a, ps, pz) } }
                }
            }
            for p in 0..np { if bud[p] > 0 { unsafe { flush16(&mut a[p * nb..(p + 1) * nb], &mut gin[p * nb..(p + 1) * nb]) } } }
        });
        for g in gin.iter_mut() { *g = rsh(*g, self.sh).clamp(-GC, GC) }
    }
    /// Weight and threshold votes for one sequence: vote(r, i) = sum over tokens of z(token, r) * x(token, i).
    fn votes(&self, x: &[u64], z: &[i32], gw: &mut [i32], gth: &mut [i32], xb: &mut [i32]) {
        let _t = Tm(2, Instant::now());
        let zs = ZS.load(std::sync::atomic::Ordering::Relaxed) as i64; let zbuf;
        let z = if zs > 1 { zbuf = sparsify(&z[..T * self.b.rows], zs); &zbuf[..] } else { z };
        if DBG.load(std::sync::atomic::Ordering::Relaxed) > 1 { let n = z[..T * self.b.rows].iter().filter(|&&v| v != 0).count(); NZ[0].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed); NZ[1].fetch_add((T * self.b.rows) as u64, std::sync::atomic::Ordering::Relaxed); }
        let (nb, rows, wi) = (self.b.nb(), self.b.rows, self.b.wi);
        let xin = self.xin; let xnb = xin * 64; let zq = ZQ.load(std::sync::atomic::Ordering::Relaxed) as u32;
        if nb == xnb && nb % 16 == 0 && zq == 0 && FAST.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            RECS.with(|m| { let mut m = m.borrow_mut();
                let rc = m.entry(self as *const Lin as usize).or_default();
                if VOTE_KERNEL.load(std::sync::atomic::Ordering::Relaxed) == 3 {
                    rc.packed_x.extend_from_slice(&x[..T * xin]);
                } else {
                    let n = rc.x.len(); rc.x.resize(n + T * nb, 0);
                    for (c, &wd) in rc.x[n..].chunks_exact_mut(64).zip(&x[..T * xin]) { for (k, o) in c.iter_mut().enumerate() { *o = (((wd >> k) & 1) as i8) * 2 - 1 } }
                }
                rc.z.extend(z[..T * rows].iter().map(|&v| v.clamp(-32767, 32767) as i16));
            });
            return
        }
        for p in 0..T { unmask(&x[p * xin..(p + 1) * xin], &mut xb[p * xnb..(p + 1) * xnb]) }
        for r in 0..rows {
            let g = &mut gw[r * nb..(r + 1) * nb]; let st = ((r / 64) * wi % xin) * 64; let first = nb.min(xnb - st);
            for p in 0..T {
                let zr = z[p * rows + r]; if zr == 0 { continue }
                let zr = match zq { 0 => zr, 1 => zr.signum(), _ => { let a = zr.unsigned_abs(); zr.signum() * (1 << ((32 - a.leading_zeros()) / zq)) } };
                gth[r] += zr;
                let xp = &xb[p * xnb..(p + 1) * xnb];
                for (g, &m) in g[..first].iter_mut().zip(&xp[st..st + first]) { *g += (zr ^ m) - m }
                for (g, &m) in g[first..].iter_mut().zip(&xp[..nb - first]) { *g += (zr ^ m) - m }
            }
        }
    }
}
struct Layer { frozen: Option<(frozen_gates::Gates, frozen_gates::Gates)>, qkv: Lin, ao: Lin, m1: Lin, m2: Lin, att: Vec<i32> } // att = H thresholds then H*T relative biases
struct Model { gated_decode: bool, active_layer: Option<usize>, recall_strength:i32, soft:Option<soft_targets::Teacher>, rank_fallback:bool, skip:Option<lexical_skip::Skip>, unary_groups:Option<Vec<u8>>, tree:Option<tree_head::Tree>, context_vocab:Option<context_vocab::ContextVocab>, attention_channels:u64, previous_keys:bool, noise: Option<head::Noise>, self_attention_only: bool, attention_fallback: bool, d: usize, w: usize, v: usize, rule: Rule, emb: BitT, layers: Vec<Layer>, head: BitT, hb: Vec<i32>, wa: i32, fin: Option<Lin>, hw: usize, embedding: embedding::Layout }

struct LT { runner:Vec<u128>, q_cache: Option<projection_cache::Cache>, m_cache: Option<projection_cache::Cache>, q: Vec<u64>, qwin: Vec<u64>, y: Vec<u64>, raw1: Vec<u64>, win1: Vec<u64>, mid: Vec<u64>, h: Vec<u64>, hwin: Vec<u64>, raw2: Vec<u64>, win2: Vec<u64>, sel: Vec<u128>, near: Vec<u128>, margins: Vec<majority::Margin> }
struct Tape { soft_rows:[usize;T], skip: Vec<i32>, head_rng: Rng, gs: Vec<i32>, xc: Vec<u64>, zf: Vec<i32>, xs: Vec<u64>, l: Vec<LT>, g: Vec<i32>, gmid: Vec<i32>, gy: Vec<i32>, gq: Vec<i32>, zq: Vec<i32>, za: Vec<i32>, z1: Vec<i32>, z2: Vec<i32>, xb: Vec<i32>, tmp: Vec<i32>, gb: Vec<i32> }
type Grad = Vec<Vec<i32>>; // tensor ids: 0 emb, 1 head, 2 head bias, then per layer 3+9l: qkv ao m1 m2 weights, their thresholds, attention ints

impl Model {
    fn new(d: usize, v: usize, rule: Rule, wmul: f64, pinit: usize, embedding: embedding::Layout, rng: &mut Rng) -> Model {
        let w = d / 64; let k = rule.k();
        let init = |lin: &mut Lin| {
            let s = (f64::from_bits(GSG.load(std::sync::atomic::Ordering::Relaxed)) * ((lin.b.wi * 64) as f64 * f64::from_bits(TERN.load(std::sync::atomic::Ordering::Relaxed))).sqrt()).round() as i32; // start every gate as "keep the stream"
            for r in 0..lin.b.rows {
                let second = r >= d;
                lin.th[r] = match rule { Rule::Xor => s, Rule::Gate | Rule::Tog => if second { -s } else { 0 }, Rule::Latch => -s, Rule::Maj => if second { -s } else { s }, Rule::Over => 0 };
            }
        };
        let layers = (0..L).map(|li| {
            let mut ao = Lin::new(w, k * d, wmul, rng); let mut m2 = Lin::new(MH * w, k * d, wmul, rng);
            init(&mut ao); init(&mut m2);
            let mut att = vec![0; H + H * T];
            let sg = ((d / H) as f64).sqrt().round() as i32;
            for h in 0..H {
                att[h] = sg;
                // optional prior: head h starts out selecting the token (h + 1) positions back
                if pinit > 0 { for o in 0..T { att[H + h * T + o] = if o == h + 1 + (if pinit == 2 { H * li } else { 0 }) { 2 * sg } else { -sg } } }
            }
            Layer { frozen: None, qkv: Lin::new(w, 3 * d, wmul, rng), ao, m1: Lin::new(w, MH * d, wmul, rng), m2, att }
        }).collect();
        let hx = HX.load(std::sync::atomic::Ordering::Relaxed);
        // optional wide readout: the head reads hx*d thresholded features of the final stream instead of the stream itself
        let (fin, hw) = if hx > 0 { TERN.store(1f64.to_bits(), std::sync::atomic::Ordering::Relaxed); FAND.store(1, std::sync::atomic::Ordering::Relaxed); (Some(Lin::new(if DR.load(std::sync::atomic::Ordering::Relaxed) > 0 { (L + 1) * w } else { w }, hx * d, wmul, rng)), hx * w) } else { (None, w) };
        Model { gated_decode:false, active_layer:None, recall_strength:0, soft:None, rank_fallback:false, skip:None, unary_groups:None, tree:None, context_vocab:None, attention_channels:0, previous_keys:false, noise: None, self_attention_only: false, attention_fallback: false, d, w, v, rule, emb: BitT::new(embedding.storage_rows(), w, rng), layers, head: BitT::new(v, hw, rng), hb: vec![0; v], wa: ((d / H) as f64).sqrt().round() as i32, fin, hw, embedding }
    }
    fn tape(&self) -> Tape {
        let (w, d) = (self.w, self.d);
        let l = (0..L).map(|_| LT { runner:if self.rank_fallback{vec![0;T*H]}else{vec![]}, q_cache: None, m_cache: None, q: vec![0; T * 3 * w], qwin: vec![0; T * 3 * w], y: vec![0; T * w], raw1: vec![0; T * 2 * w], win1: vec![0; T * 2 * w], mid: vec![0; T * w],
            h: vec![0; T * MH * w], hwin: vec![0; T * MH * w], raw2: vec![0; T * 2 * w], win2: vec![0; T * 2 * w], sel: vec![0; T * H], near: vec![0; T * H], margins: if MARGIN.load(std::sync::atomic::Ordering::Relaxed) { vec![majority::Margin::default(); T*H] } else { vec![] } }).collect();
        let hx = self.hw / w; let mx = MH.max(hx).max(3).max(L + 1);
        Tape { soft_rows:[0;T], skip:vec![0;if self.skip.is_some(){T*self.v}else{0}], head_rng: Rng(7523), gs: vec![0; (L + 1) * T * d], xc: vec![0; T * (L + 1) * w], zf: vec![0; T * self.hw * 64], xs: vec![0; (L + 1) * T * w], l, g: vec![0; T * d], gmid: vec![0; T * d], gy: vec![0; T * d], gq: vec![0; T * 3 * d], zq: vec![0; T * 3 * d], za: vec![0; T * 2 * d], z1: vec![0; T * MH * d], z2: vec![0; T * 2 * d], xb: vec![0; T * mx * d], tmp: vec![0; mx * d], gb: vec![0; T * mx * d] }
    }
    fn grad(&self) -> Grad { self.gradient_storage(true) }
    fn gradient_storage(&self, embedding: bool) -> Grad {
        let mut g = vec![vec![0; if embedding { self.emb.s.len() } else { 0 }], vec![0; self.head.s.len()], vec![0; self.v]];
        for ly in &self.layers {
            for l in [&ly.qkv, &ly.ao, &ly.m1, &ly.m2] { g.push(vec![0; l.b.s.len()]) }
            for l in [&ly.qkv, &ly.ao, &ly.m1, &ly.m2] { g.push(vec![0; l.th.len()]) }
            g.push(vec![0; ly.att.len()]);
        }
        if let Some(f) = &self.fin { g.push(vec![0; f.b.s.len()]); g.push(vec![0; f.th.len()]) }
        g
    }
    #[inline] fn part(&self, q: &[u64], which: usize, h: usize) -> u64 {
        let dh = self.d / H; let o = which * self.d + h * dh;
        (q[o >> 6] >> (o & 63)) & if dh == 64 { !0 } else { (1u64 << dh) - 1 }
    }
    fn attend(&self, li: usize, inp: &[u64], t: &mut LT, start: usize, positions: usize) {
        let (ly, w, dh) = (&self.layers[li], self.w, self.d / H);
        ly.qkv.apply_cached(&inp[start*w..positions*w], &mut t.q[start*3*w..positions*3*w], &mut t.qwin[start*3*w..positions*3*w], &mut t.q_cache);
        t.y[start*w..positions*w].fill(0);
        for p in start..positions {
            let qp = &t.q[p * 3 * w..(p + 1) * 3 * w];
            for h in 0..H {
                let (qh, th) = (self.part(qp, 0, h), ly.att[h]);
                let (mut pl, mut cnt, mut sel, mut near) = ([0u64; 8], 0u32, 0u128, 0u128); // bit-sliced per-channel counters
                let mut best = (i32::MIN, 0);
                let mut second = (i32::MIN, 0);
                let first = if self.self_attention_only { p } else { 0 };
                let last = if self.previous_keys && !self.self_attention_only { p.saturating_sub(1) } else { p };
                for j in first..=last {
                    let kj = &t.q[j * 3 * w..(j + 1) * 3 * w];
                    let score = dh as i32 - 2 * (qh ^ self.part(kj, 1, h)).count_ones() as i32 + ly.att[H + h * T + (p - j)] - th;
                    if self.attention_fallback && score >= best.0 { second=best; best = (score, j) }
                    else if self.rank_fallback && score>=second.0 {second=(score,j);}
                    if score.abs() <= self.wa { near |= 1u128 << j }
                    if score > 0 {
                        sel |= 1u128 << j; cnt += 1;
                        let mut c = self.part(kj, 2, h);
                        for b in pl.iter_mut() { let nc = *b & c; *b ^= c; c = nc; if c == 0 { break } }
                    }
                }
                if self.rank_fallback {
                    t.runner[p*H+h] = if cnt==0 && second.0!=i32::MIN && best.0-second.0 <= 2*self.wa {1u128<<second.1} else {0};
                }
                if self.attention_fallback && cnt == 0 {
                    let j = best.1;
                    sel = 1u128 << j;
                    pl[0] = self.part(&t.q[j * 3 * w..(j + 1) * 3 * w], 2, h);
                    cnt = 1;
                }
                t.sel[p * H + h] = sel; t.near[p * H + h] = near;
                let need = (cnt + 1) / 2; // majority: ones >= ceil(n/2)
                let (mut gt, mut eq) = (0u64, !0u64);
                for b in (0..8).rev() { if (need >> b) & 1 == 0 { gt |= eq & pl[b]; eq &= !pl[b] } else { eq &= pl[b] } }
                if !t.margins.is_empty() { t.margins[p * H + h] = majority::Margin::from_planes(&pl, cnt, eq); }
                let o = p * self.d + h * dh; t.y[o >> 6] |= ((gt | eq) & if dh == 64 { !0 } else { (1u64 << dh) - 1 }) << (o & 63);
            }
        }
    }
    /// Forward one block, recording everything the backward pass needs. Returns bits flipped by (attention, MLP).
    fn block(&self, li: usize, tp: &mut Tape, start: usize, positions: usize) -> (u32, u32) {
        let (w, ly, k, n) = (self.w, &self.layers[li], self.rule.k(), T * self.w);
        let (lo, hi) = tp.xs.split_at_mut((li + 1) * n); let (inp, out) = (&lo[li * n..], &mut hi[..n]);
        let t = &mut tp.l[li];
        let (mut fa, mut fm) = (0, 0);
        let range = start*w..positions*w;
        if ly.frozen.as_ref().is_some_and(|(ao, _)| ao.closed) {
            t.mid[range.clone()].copy_from_slice(&inp[range.clone()]);
        } else {
            self.attend(li, inp, t, start, positions);
            for p in start..positions {
                let attention = &t.y[p*w..(p+1)*w];
                let gates = &mut t.raw1[p*2*w..p*2*w+k*w];
                if let Some((ao, _)) = &ly.frozen {
                    ao.apply(attention, gates);
                } else if self.gated_decode {
                    gated_decode::apply(&ly.ao, attention, self.attention_channels, gates);
                } else {
                    ly.ao.apply(attention, gates, &mut t.win1[p*2*w..p*2*w+k*w]);
                }
                if self.attention_channels!=0 {
                    for i in 0..w {
                        let gate=p*2*w+w+i;
                        t.raw1[gate]|=self.attention_channels;
                        t.win1[gate]&=!self.attention_channels;
                    }
                }
                for i in 0..w {
                    let s = inp[p * w + i]; let nw = self.rule.apply(s, t.raw1[p * 2 * w + i], t.raw1[p * 2 * w + w + i]);
                    fa += (s ^ nw).count_ones(); t.mid[p * w + i] = nw;
                }
            }
        }
        if ly.frozen.as_ref().is_some_and(|(_, m2)| m2.closed) {
            out[range.clone()].copy_from_slice(&t.mid[range]);
            return (fa, 0);
        }
        ly.m1.apply_cached(&t.mid[start*w..positions*w], &mut t.h[start*MH*w..positions*MH*w], &mut t.hwin[start*MH*w..positions*MH*w], &mut t.m_cache);
        for p in start..positions {
            let hidden = &t.h[p*MH*w..(p+1)*MH*w];
            let gates = &mut t.raw2[p*2*w..p*2*w+k*w];
            if let Some((_, m2)) = &ly.frozen {
                m2.apply(hidden, gates);
            } else if self.gated_decode {
                gated_decode::apply(&ly.m2, hidden, 0, gates);
            } else {
                ly.m2.apply(hidden, gates, &mut t.win2[p*2*w..p*2*w+k*w]);
            }
            for i in 0..w {
                let s = t.mid[p * w + i]; let nw = self.rule.apply(s, t.raw2[p * 2 * w + i], t.raw2[p * 2 * w + w + i]);
                fm += (s ^ nw).count_ones(); out[p * w + i] = nw;
            }
        }
        (fa, fm)
    }
    fn embedding_address(&self, tokens: &[u16], pos: usize, word: usize) -> usize {
        match &self.context_vocab {
            Some(vocab) => vocab.classes[vocab.row(tokens, pos)] * self.w + word,
            None => self.embedding.address(tokens, pos, word),
        }
    }
    fn forward(&self, toks: &[u16], tp: &mut Tape, noise: f64, nr: &mut Rng, fl: &mut [u64]) {
        self.forward_from(toks,tp,noise,nr,fl,0);
    }
    fn forward_from(&self, toks: &[u16], tp: &mut Tape, noise: f64, nr: &mut Rng, fl: &mut [u64], start:usize) {
        let positions = toks.len().min(T);
        let (w, n) = (self.w, T * self.w);
        for p in start..positions {
            if let Some(teacher)=&self.soft {tp.soft_rows[p]=teacher.contexts.row(toks,p);}
            if let Some(skip)=&self.skip {skip.project(toks,p,&mut tp.skip[p*self.v..(p+1)*self.v]);}
            let x = &mut tp.xs[p * w..(p + 1) * w];
            if let Some(dict) = &self.context_vocab {
                x.copy_from_slice(self.emb.row(dict.classes[dict.row(toks, p)]));
            } else {
                for (word, dst) in x.iter_mut().enumerate() {
                    *dst = self.emb.w[self.embedding.address(toks, p, word)];
                }
            }
        }
        for j in 0..=L {
            if noise > 0.0 { for wd in tp.xs[j * n..(j + 1) * n].iter_mut() { for b in 0..64 { if nr.f() < noise { *wd ^= 1u64 << b } } } }
            if j < L { let (a, m) = self.block(j, tp, start, positions); fl[2 * j] += a as u64; fl[2 * j + 1] += m as u64 }
        }
    }
    /// What the readout sees at position p: the stream after block lvl-1, or with dr=1 the streams after every block side by side.
    fn readin<'a>(&self, xs: &'a [u64], lvl: usize, p: usize, buf: &'a mut [u64; 64]) -> &'a [u64] {
        let (w, n) = (self.w, T * self.w);
        if DR.load(std::sync::atomic::Ordering::Relaxed) == 0 { return &xs[lvl * n + p * w..lvl * n + (p + 1) * w] }
        for j in 0..=L { buf[j * w..(j + 1) * w].copy_from_slice(&xs[j * n + p * w..j * n + (p + 1) * w]) }
        &buf[..(L + 1) * w]
    }
    fn logits(&self, x: &[u64], out: &mut [f64]) {
        let mut ex = [0u64; 128]; let mut wn = [0u64; 128];
        self.logits_ex(x, out, &mut ex, &mut wn);

    }
    /// Logits; `ex` receives the bits the head actually read and `wn` their backward windows.
    fn logits_ex(&self, x: &[u64], out: &mut [f64], ex: &mut [u64], wn: &mut [u64]) {
        self.readout(x, ex, wn);
        if let Some(tree)=&self.tree {tree.logits(self,ex,out);return}
        let scale = self.logit_scale();
        for (id, logit) in out.iter_mut().enumerate() {
            *logit = self.integer_logit(ex, id) as f64 * scale;
        }
    }
    fn readout(&self, x: &[u64], ex: &mut [u64], wn: &mut [u64]) {
        if let Some(fin) = &self.fin { fin.apply(x, &mut ex[..self.hw], &mut wn[..self.hw]); }
        else { ex[..self.hw].copy_from_slice(&x[..self.hw]); }
    }
    fn logit_scale(&self) -> f64 {
        f64::from_bits(LSC.load(std::sync::atomic::Ordering::Relaxed)) / ((self.hw * 64) as f64).sqrt()
    }
    fn integer_logit(&self, ex: &[u64], id: usize) -> i32 {
        let distance: u32 = self.head.row(id).iter().zip(ex).map(|(w,x)| (w^x).count_ones()).sum();
        (self.hw * 64) as i32 - 2 * distance as i32 + self.hb[id]
    }
    /// Cross-entropy of the stream after block `lvl-1` read by the head. If `gr` is given, adds the head votes and the stream signal.
    fn head_loss(&self, tp: &mut Tape, lvl: usize, tgt: &[u16], mut gr: Option<&mut Grad>) -> f64 {
        self.head_objective(tp, lvl, tgt, gr.take(), None)
    }
    fn head_objective(&self, tp: &mut Tape, lvl: usize, tgt: &[u16], mut gr: Option<&mut Grad>, foil: Option<u16>) -> f64 {
        let (w, d, n) = (self.w, self.d, T * self.w);
        if let Some(tree)=&self.tree {return tree.loss(self,tp,lvl,tgt,gr)}
        let noise = self.noise.as_ref().filter(|_| gr.is_some());
        let count = if foil.is_some() {2} else {noise.map_or(self.v, |n| n.count + 1)};
        let mut logits = vec![0.0; count]; let lg = logits.as_mut_slice();
        let mut indices: Vec<usize> = (0..count).collect();
        let mut errors = vec![0; count]; let mut tot = 0.0;
        for p in 0..T {
            if foil.is_some() && p + 1 != T { continue; }
            let mut rb = [0u64; 64]; let x = self.readin(&tp.xs, lvl, p, &mut rb); let xl = x.len(); let dr = xl > w;
            if dr { tp.xc[p * xl..(p + 1) * xl].copy_from_slice(x) }
            let (mut ex, mut wn) = ([0u64; 128], [0u64; 128]);
            self.readout(x, &mut ex, &mut wn);
            let scale = self.logit_scale();
            let id = usize::from(tgt[p]);
            let target = if let Some(foil) = foil {
                indices.copy_from_slice(&[id, usize::from(foil)]);
                0
            } else if let Some(noise) = noise {
                noise.classes(tgt[p], &mut tp.head_rng, &mut indices);
                0
            } else { id };
            for (logit, &row) in lg.iter_mut().zip(&indices) {
                let base=if self.skip.is_some(){tp.skip[p*self.v+row]}else{0};
                *logit = f64::from(base+self.integer_logit(&ex, row))*scale;
                if let Some(n) = noise.filter(|_| foil.is_none()) { *logit -= n.correction(row); }
            }
            tot += head::cross_entropy(lg, target, &mut errors, gr.is_some());
            if let Some(gr) = gr.as_deref_mut() {
                if foil.is_some() {
                    for e in &mut errors { *e *= 8; }
                }
                if let Some(teacher)=self.soft.as_ref().filter(|_| foil.is_none()) {teacher.smooth(tp.soft_rows[p],target,&mut errors);}
                let hd = self.hw * 64;
                if foil.is_none() && self.noise.is_none() && head::packed_votes() {
                    self.head.head_back(&ex[..self.hw], &errors[..self.v], &mut tp.tmp[..hd]);
                } else {
                    unpack(&ex[..self.hw], &mut tp.xb[..hd]);
                    tp.tmp[..hd].fill(0);
                    for (&c, &err) in indices.iter().zip(&errors) {
                        let e = i32::from(err);
                        if e == 0 { continue }
                        gr[2][c] += e;
                        for (g, &x) in gr[1][c * hd..(c + 1) * hd].iter_mut().zip(&tp.xb[..hd]) { *g += e * x }
                        for (g, &s) in tp.tmp[..hd].iter_mut().zip(&self.head.s[c * hd..(c + 1) * hd]) { *g += e * s as i32 }
                    }
                }
                if self.fin.is_some() {
                    let z = &mut tp.zf[p * hd..(p + 1) * hd];
                    for i in 0..hd { z[i] = if bit(&wn, i) { rsh(tp.tmp[i], 2) } else { 0 } }
                } else { for i in 0..d { tp.g[p * d + i] += rsh(tp.tmp[i], 2) } }
            }
        }
        if let (Some(fin), Some(gr)) = (&self.fin, gr) {
            let fi = 3 + 9 * L; let (a, b) = gr.split_at_mut(fi + 1);
            let xn = fin.xin * 64; fin.back_batch(&tp.zf, T, &mut tp.gb);
            for p in 0..T { if xn > d { for j in 0..=L { for i in 0..d { tp.gs[(j * T + p) * d + i] += tp.gb[p * xn + j * d + i] } } } else { for i in 0..d { tp.g[p * d + i] += tp.gb[p * xn + i] } } }
            let Tape { xs, zf, xb, xc, .. } = tp;
            fin.votes(if fin.xin > w { &xc[..] } else { &xs[lvl * n..(lvl + 1) * n] }, zf, &mut a[fi], &mut b[0], xb);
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
    fn block_back(&self, li: usize, tp: &mut Tape, gr: &mut Grad, tokens: &[u16]) {
        let (w, d, ly, dh, k, n) = (self.w, self.d, &self.layers[li], self.d / H, self.rule.k(), T * self.w);
        let base = 3 + 9 * li;
        let Tape { xs, l, g, gmid, gy, gq, zq, za, z1, z2, xb, gb, .. } = tp; let kd = k * d;
        let (inp, t) = (&xs[li * n..(li + 1) * n], &l[li]);
        let (gw, gt) = gr.split_at_mut(base + 4); let gw = &mut gw[base..];
        for p in 0..T {
            for i in 0..w {
                let (za, zb) = z2[p * kd..(p + 1) * kd].split_at_mut(d);
                self.gate_back(t.mid[p * w + i], t.raw2[p * 2 * w + i], t.raw2[p * 2 * w + w + i], &g[p * d + i * 64..p * d + (i + 1) * 64], &mut gmid[p * d + i * 64..p * d + (i + 1) * 64],
                    &mut za[i * 64..(i + 1) * 64], if k == 2 { Some(&mut zb[i * 64..(i + 1) * 64]) } else { None }, t.win2[p * 2 * w + i], t.win2[p * 2 * w + w + i]);
            }
        }
        let exact = EXACT.load(std::sync::atomic::Ordering::Relaxed);
        if exact > 0 {
            for p in 0..T {
                ly.m2.back_gate(&t.h[p * MH * w..(p + 1) * MH * w], &t.mid[p * w..(p + 1) * w],
                    &t.raw2[p * 2 * w..(p + 1) * 2 * w], &g[p * d..(p + 1) * d], self.rule, exact, &mut gb[p * MH * d..(p + 1) * MH * d]);
            }
        } else { ly.m2.back_batch(&z2[..T * kd], T, gb); }
        for p in 0..T { let zp = &mut z1[p * MH * d..(p + 1) * MH * d]; for r in 0..MH * d { zp[r] = if bit(&t.hwin[p * MH * w..], r) { gb[p * MH * d + r] } else { 0 } } }
        let local = LOCAL_CODE.load(std::sync::atomic::Ordering::Relaxed);
        if local > 0 {
            for p in 0..T {
                let words = p * MH * w..(p + 1) * MH * w;
                local_code::supervise(&t.h[words.clone()], &t.hwin[words], &mut z1[p * MH * d..(p + 1) * MH * d], tokens[p + 1], local);
            }
        }
        ly.m1.back_batch(z1, T, gb);
        for i in 0..T * d { gmid[i] = (gmid[i] + gb[i]).clamp(-GC, GC) }
        for p in 0..T {
            for i in 0..w {
                let (za, zb) = za[p * kd..(p + 1) * kd].split_at_mut(d);
                self.gate_back(inp[p * w + i], t.raw1[p * 2 * w + i], t.raw1[p * 2 * w + w + i], &gmid[p * d + i * 64..p * d + (i + 1) * 64], &mut g[p * d + i * 64..p * d + (i + 1) * 64],
                    &mut za[i * 64..(i + 1) * 64], if k == 2 { Some(&mut zb[i * 64..(i + 1) * 64]) } else { None }, t.win1[p * 2 * w + i], t.win1[p * 2 * w + w + i]);
            }
        }
        if exact > 0 {
            for p in 0..T {
                ly.ao.back_gate(&t.y[p * w..(p + 1) * w], &inp[p * w..(p + 1) * w],
                    &t.raw1[p * 2 * w..(p + 1) * 2 * w], &gmid[p * d..(p + 1) * d], self.rule, exact, &mut gy[p * d..(p + 1) * d]);
            }
        } else { ly.ao.back_batch(&za[..T * kd], T, gy); }
        // attention: selected values receive the output signal; near-threshold scores receive (signal . value)
        gq.fill(0); let ga = &mut gt[4];
        for p in 0..T {
            for h in 0..H {
                let (sel, near) = (t.sel[p * H + h], t.near[p * H + h]);
                let gyh = &gy[p * d + h * dh..p * d + (h + 1) * dh];
                let qh = self.part(&t.q[p * 3 * w..(p + 1) * 3 * w], 0, h);
                let runner=t.runner.get(p*H+h).copied().unwrap_or(0);
                let rank_vote=if runner!=0 {
                    let value=|mask:u128| self.part(&t.q[mask.trailing_zeros() as usize*3*w..],2,h);
                    routing::route_vote(gyh,value(sel),value(runner))
                }else{0};
                for j in 0..=p {
                    let (s, nr) = ((sel >> j) & 1 == 1, (near >> j) & 1 == 1);
                    let runner_key=runner & (1u128<<j) != 0;
                    if !s && !nr && !runner_key { continue }
                    let qj = &t.q[j * 3 * w..(j + 1) * 3 * w];
                    let vj = self.part(qj, 2, h);
                    let margin = t.margins.get(p * H + h);
                    if s {
                        let mask = margin.map_or(!0, |m| m.value(vj));
                        let values = &mut gq[j * 3 * d + 2 * d + h * dh..][..dh];
                        for (lane, (a, &b)) in values.iter_mut().zip(gyh).enumerate() {
                            *a += if (mask >> lane) & 1 == 1 { b } else { b / 4 };
                        }
                    }
                    if nr || (runner!=0 && (s || runner_key)) {
                        let kj = self.part(qj, 1, h);
                        let mask = margin.map_or(!0, |m| m.selection(vj, s, sel.count_ones()));
                        let mut ds = 0; for c in 0..dh {
                            let g = if (mask >> c) & 1 == 1 { gyh[c] } else { gyh[c] / 4 };
                            ds += if (vj >> c) & 1 == 1 { g } else { -g }
                        }
                        let ds = if nr{rsh(ds,3)}else{0} + if runner_key{-rank_vote}else if s{rank_vote}else{0}; if ds == 0 { continue }
                        for c in 0..dh {
                            gq[p * 3 * d + h * dh + c] += if (kj >> c) & 1 == 1 { ds } else { -ds };
                            gq[j * 3 * d + d + h * dh + c] += if (qh >> c) & 1 == 1 { ds } else { -ds };
                        }
                        ga[H + h * T + (p - j)] += ds; ga[h] -= ds;
                    }
                }
            }
        }
        if self.recall_strength>0 {
            routing::recall_loss(self,li,tokens,t,gq,ga,self.recall_strength);
        }
        for p in 0..T {
            let z = &mut zq[p * 3 * d..(p + 1) * 3 * d];
            for r in 0..3 * d { z[r] = if bit(&t.qwin[p * 3 * w..], r) { gq[p * 3 * d + r].clamp(-GC, GC) } else { 0 } }
        }
        if local > 0 {
            for p in 0..T {
                for (branch, target) in [tokens[p + 1], tokens[p], tokens[p]].into_iter().enumerate() {
                    let row = 3 * p + branch;
                    let words = row * w..(row + 1) * w;
                    local_code::supervise(&t.q[words.clone()], &t.qwin[words], &mut zq[row * d..(row + 1) * d], target, local);
                }
            }
        }
        // A block-coordinate step only needs input signals above the active
        // layer, and parameter votes inside the active layer.
        if self.active_layer != Some(li) {
            ly.qkv.back_batch(zq, T, gb);
            for i in 0..T * d { g[i] = (g[i] + gb[i]).clamp(-GC, GC) }
        }
        if self.active_layer.is_some_and(|active| active != li) { return; }
        ly.qkv.votes(inp, zq, &mut gw[0], &mut gt[0], xb);
        ly.ao.votes(&t.y, &za[..T * kd], &mut gw[1], &mut gt[1], xb);
        ly.m1.votes(&t.mid, z1, &mut gw[2], &mut gt[2], xb);
        ly.m2.votes(&t.h, &z2[..T * kd], &mut gw[3], &mut gt[3], xb);
    }
    /// loc: 0 = one loss at the top, 1 = also a head loss after every block, 2 = each block trained only by its own head loss.
    fn train_seq(&self, toks: &[u16], tp: &mut Tape, gr: &mut Grad, loc: usize) -> f64 {
        self.train_guided(toks,tp,gr,loc,None,None)
    }
    fn train_guided(&self, toks: &[u16], tp: &mut Tape, gr: &mut Grad, loc:usize, teacher:Option<(&[u64],i32)>, foil: Option<u16>) -> f64 {
        let mut fl = [0u64; 2 * L]; let d = self.d;
        { let _t = Tm(0, Instant::now()); self.forward(toks, tp, 0.0, &mut Rng(0), &mut fl); }
        let _t = Tm(3, Instant::now()); tp.g.fill(0); tp.gs.fill(0); let loss = self.head_objective(tp, L, &toks[1..], Some(gr), foil); let nd = T * d;
        for l in (0..L).rev() {
            if l + 1 < L && loc > 0 { self.head_loss(tp, l + 1, &toks[1..], Some(gr)); }
            for i in 0..nd { tp.g[i] += tp.gs[(l + 1) * nd + i] }
            if let Some((target,strength))=teacher {
                let n=T*self.w;
                distill::guide(&tp.xs[(l+1)*n..(l+2)*n],&target[l*n..(l+1)*n],&mut tp.g,strength);
            }
            self.block_back(l, tp, gr, toks);
            if self.active_layer == Some(l) { return loss; }
            if DBG.load(std::sync::atomic::Ordering::Relaxed) > 0 { let (mut sm, mut nzc, mut sat) = (0u64, 0u64, 0u64); for &x in tp.g.iter() { sm += x.unsigned_abs() as u64; nzc += (x != 0) as u64; sat += (x.abs() >= GC) as u64 } GS[l * 3].fetch_add(sm, std::sync::atomic::Ordering::Relaxed); GS[l * 3 + 1].fetch_add(nzc, std::sync::atomic::Ordering::Relaxed); GS[l * 3 + 2].fetch_add(sat, std::sync::atomic::Ordering::Relaxed); }
            if loc == 2 && l > 0 { tp.g.fill(0) }
        }
        for i in 0..nd { tp.g[i] += tp.gs[i] }
        if gr[0].is_empty() {
            return loss;
        }
        for p in 0..T {
            for word in 0..self.w {
                let index = self.embedding_address(toks, p, word);
                let votes = &mut gr[0][index * 64..][..64];
                for (vote, &g) in votes.iter_mut().zip(&tp.g[p * d + word * 64..]) { *vote += g; }
            }
        }
        loss
    }
    fn deferred(&self) -> Vec<(usize, usize, usize, usize, usize)> {
        let mut v = vec![]; if FAST.load(std::sync::atomic::Ordering::Relaxed) == 0 || ZQ.load(std::sync::atomic::Ordering::Relaxed) > 0 { return v }
        if self.tree.is_none() && self.noise.is_none() && head::packed_votes() {
            v.push((1, 2, &self.head as *const BitT as usize, self.v, self.hw * 64));
        }
        let mut add = |l: &Lin, wid: usize, tid: usize| if l.b.nb() == l.xin * 64 && l.b.nb() % 16 == 0 { v.push((wid, tid, l as *const Lin as usize, l.b.rows, l.b.nb())) };
        for (li, ly) in self.layers.iter().enumerate() { for (j, l) in [&ly.qkv, &ly.ao, &ly.m1, &ly.m2].into_iter().enumerate() { add(l, 3 + 9 * li + j, 3 + 9 * li + 4 + j) } }
        if let Some(f) = &self.fin { add(f, 3 + 9 * L, 3 + 9 * L + 1) }
        v
    }
    fn bits(&mut self, id: usize) -> Option<&mut BitT> {
        if id >= 3 + 9 * L { return if id == 3 + 9 * L { self.fin.as_mut().map(|f| &mut f.b) } else { None } }
        match id { 0 => Some(&mut self.emb), 1 => Some(&mut self.head), 2 => None, _ => { let ly = &mut self.layers[(id - 3) / 9]; match (id - 3) % 9 { 0 => Some(&mut ly.qkv.b), 1 => Some(&mut ly.ao.b), 2 => Some(&mut ly.m1.b), 3 => Some(&mut ly.m2.b), _ => None } } }
    }
    fn ints(&mut self, id: usize) -> &mut Vec<i32> {
        if id == 2 { return &mut self.hb }
        if id >= 3 + 9 * L { return &mut self.fin.as_mut().unwrap().th }
        let ly = &mut self.layers[(id - 3) / 9];
        match (id - 3) % 9 { 4 => &mut ly.qkv.th, 5 => &mut ly.ao.th, 6 => &mut ly.m1.th, 7 => &mut ly.m2.th, _ => &mut ly.att }
    }
}

fn vloss(m: &Model, tapes: &mut [Tape], tr: &[u16], starts: &[usize]) -> f64 {
    let ch = starts.len().div_ceil(tapes.len()).max(1);
    let t: f64 = std::thread::scope(|sc| { let hs: Vec<_> = tapes.iter_mut().zip(starts.chunks(ch)).map(|(tp, part)| sc.spawn(move || { let mut fl = [0u64; 2 * L]; part.iter().map(|&st| { let toks = &tr[st..st + T + 1]; m.forward(toks, tp, 0.0, &mut Rng(0), &mut fl); m.head_loss(tp, L, &toks[1..], None) }).sum::<f64>() })).collect(); hs.into_iter().map(|h| h.join().unwrap()).sum() });
    t / (starts.len() * T) as f64
}
/// Batch-one prefill, including the optional wide readout and every vocabulary logit.
fn inference_time(m: &Model, tape: &mut Tape, validation: &[u16], starts: &[usize], reps: usize) -> f64 {
    assert!(reps > 0);
    let mut logits = vec![0.0; m.v];
    let mut flips = [0; 2 * L];
    let mut scratch = [0; 64];
    let start = Instant::now();
    for i in 0..reps {
        let p = starts[i % starts.len()];
        m.forward(&validation[p..p + T], tape, 0.0, &mut Rng(0), &mut flips);
        for pos in 0..T {
            m.logits(m.readin(&tape.xs, L, pos, &mut scratch), &mut logits);
            std::hint::black_box(&logits);
        }
    }
    start.elapsed().as_secs_f64() * 1e6 / (reps * T) as f64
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
    assert!(d > 0 && d % 64 == 0 && d % H == 0 && d / H <= 64 && 64 % (d / H) == 0);

    let wordcodec = kv.get("wordcodec").map(|path| prose_codec::Codec::load(path));
    let standalone = kv.contains_key("repack") || kv.contains_key("passages") || (kv.contains_key("prompt") && (kv.contains_key("contexts") || kv.contains_key("skipdict") || wordcodec.is_some()) && !kv.contains_key("joint"));
    let text = if standalone && wordcodec.is_some() {
        vec![]
    } else if standalone {
        assert!(kv.contains_key("load"), "standalone inference requires a checkpoint");
        let dict = fs::read(kv.get("contexts").or_else(||kv.get("skipdict")).unwrap()).expect("read context vocabulary");
        assert!(dict.starts_with(b"CTX1"));
        dict[5..5 + usize::from(dict[4])].to_vec()
    } else {
        fs::read(s("corpus", "input.txt")).expect("read corpus")
    };
    let mut chars: Vec<u8> = if wordcodec.is_some() { Vec::new() } else { text.clone() }; chars.sort(); chars.dedup();
    let cut = text.len() * 9 / 10;
    let pieces = kv.get("pieces").map(|p| pieces::Pieces::load(p, &chars));

    let encode = |x: &[u8]| match (&pieces, &wordcodec) {
        (_,Some(c)) => c.encode_pieces(x),
        (Some(bpe),None) => bpe.encode(x),
        _ => x.iter().map(|c| chars.binary_search(c).unwrap() as u16).collect(),
    };
    let mut all_train=encode(&text[..cut]);
    let mut ends=vec![all_train.len()];
    if let Some(temp)=kv.get("piece_temp").filter(|_| !kv.contains_key("bytewindows")) {
        let dict=pieces.as_ref().expect("sampling requires a tokenizer");
        let mut gen=Rng(174+seed);
        for _ in 0..3 {
            all_train.extend(dict.sample(&text[..cut],temp.parse().unwrap(),&mut gen));
            ends.push(all_train.len());
        }
    }
    if let Some(path) = kv.get("export_segments") {
        let mut data = b"SEG1".to_vec();
        data.extend_from_slice(&pieces.as_ref().expect("requires pieces").signature().to_le_bytes());
        data.extend_from_slice(&(ends.len() as u32).to_le_bytes());
        for end in ends { data.extend_from_slice(&(end as u32).to_le_bytes()); }
        for id in all_train { data.extend_from_slice(&id.to_le_bytes()); }
        fs::write(path, data).expect("write tokenizations");
        return;
    }
    let valid=encode(&text[cut..]);
    let v = wordcodec.as_ref().map_or_else(||pieces.as_ref().map_or(chars.len(), |b| b.words.len()),|c|c.pieces().len());
    let va = valid.as_slice();
    let ntr = kv.get("ntr").map(|v| v.parse::<usize>().unwrap()).unwrap_or(all_train.len());
    let tr = &all_train[..ntr];
    let mut vocab_header = chars.clone();
    if let Some(c)=&wordcodec {vocab_header.extend_from_slice(b"WPC1");vocab_header.extend_from_slice(&c.signature.to_le_bytes());}
    if let Some(bpe) = &pieces { vocab_header.extend_from_slice(&bpe.signature().to_le_bytes()); }
    let init_seed = seed.wrapping_mul(7919).wrapping_add(1);
    let mut rng = Rng(init_seed);
    LSC.store(f("ls", 1.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    GSG.store(f("gs", 3.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    TERN.store(f("tern", 1.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    HX.store(f("hx", 0.0) as usize, std::sync::atomic::Ordering::Relaxed);
    DBG.store(f("dbg", 0.0) as usize, std::sync::atomic::Ordering::Relaxed);
    DR.store(f("dr", 0.0) as usize, std::sync::atomic::Ordering::Relaxed);
    ZQ.store(f("zq", 0.0) as usize, std::sync::atomic::Ordering::Relaxed);
    FAST.store(f("fast", 1.0) as usize, std::sync::atomic::Ordering::Relaxed);
    let vote_kernel = kv.get("vk").map(String::as_str).unwrap_or(if bsz >= 128 { "lookup" } else { "avx2" });
    VOTE_KERNEL.store(match vote_kernel { "avx2" | "0" => 0, "planes" | "1" => 1, "lookup" | "3" => 3,
        _ => panic!("vk must be avx2, planes, or lookup") }, std::sync::atomic::Ordering::Relaxed);
    ZS.store(f("zs", 0.0) as usize, std::sync::atomic::Ordering::Relaxed); ZB.store(f("zb", 0.0) as usize, std::sync::atomic::Ordering::Relaxed);
    FAND.store(f("fan", 1.0) as usize, std::sync::atomic::Ordering::Relaxed);
    MARGIN.store(f("margin", 0.0) != 0.0, std::sync::atomic::Ordering::Relaxed);
    let local = f("localcode", 0.0) as i32;
    assert!((0..=GC).contains(&local));
    LOCAL_CODE.store(local, std::sync::atomic::Ordering::Relaxed);
    let exact = f("exact", 0.0) as i32;
    assert!(exact == 0 || ((1..=32).contains(&exact) && f("fan", 1.0) == 1.0 && f("tern", 1.0) == 1.0));
    EXACT.store(exact, std::sync::atomic::Ordering::Relaxed);
    let bos = kv.get("bos").map_or(pieces.is_some(), |x| x == "1");
    assert!(!bos || pieces.is_some(), "BOS training requires pieces");
    let context_vocab = kv.get("contexts").map(|path| {
        assert!(pieces.is_none() && !kv.contains_key("ngram") && !kv.contains_key("lags"));
        let mut vocab = context_vocab::ContextVocab::load(path, &chars);
        if let Some(mapping) = kv.get("classes") {
            vocab.assign(mapping);
        }
        vocab_header.extend_from_slice(b"CTX1");
        vocab_header.extend_from_slice(&vocab.signature.to_le_bytes());
        vocab
    });
    let inputs=context_vocab.as_ref().map_or(v+usize::from(bos), |dict| dict.len());
    let mut embedding = embedding::Layout::new(d / 64, inputs, f("ngram", 1.0) as usize, f("buckets", 1024.0) as usize);
    let context_words = kv.get("lags").map(|lags| lags.split(',')
        .map(|n| n.parse::<usize>().expect("lags must be comma-separated character offsets" )).collect::<Vec<_>>());
    if let Some(lags) = context_words {
        let words = embedding.lags.len();
        assert!(lags.len() <= words && lags.iter().all(|&lag| lag < T));
        for (word, lag) in embedding.lags.iter_mut().enumerate() { *lag = lags[word * lags.len() / words]; }
    }
    let mut m = Model::new(d, v, rule, wmul, f("pinit", 0.0) as usize, embedding, &mut rng);
    m.context_vocab = context_vocab;
    if let Some(path)=kv.get("skipdict") {
        let dict=context_vocab::ContextVocab::load(path,&chars);
        let sig=prose_codec::Codec::load(&kv["codec"]).signature;
        if let Some(dest)=kv.get("fitskip"){
            lexical_skip::Skip::fit(dest,&kv["targets"],&dict,sig,m.logit_scale(),m.v,f("skipgain",4.) as i32);
            return;
        }
        vocab_header.extend_from_slice(b"SKP1");vocab_header.extend(dict.signature.to_le_bytes());vocab_header.extend(sig.to_le_bytes());
        let encoded=fs::read(&kv["skip"]).expect("read skip bank");
        vocab_header.extend(encoded.iter().fold(0xcbf29ce484222325u64,|h,&b|(h^u64::from(b)).wrapping_mul(0x100000001b3)).to_le_bytes());
        m.skip=Some(lexical_skip::Skip::load(&kv["skip"],dict,sig,m.logit_scale(),m.v));
    }
    if let Some(n)=kv.get("attchannels"){
        let n=n.parse::<u32>().unwrap();assert!(n<=64 && matches!(rule, Rule::Gate));
        m.attention_channels=u64::MAX.checked_shr(64-n).unwrap_or(0);
        m.previous_keys=kv.get("previous").is_some_and(|s|s=="1");
        vocab_header.extend_from_slice(b"ACH1");vocab_header.extend([n as u8,u8::from(m.previous_keys)]);
    }
    m.attention_fallback = match kv.get("attfallback").map(String::as_str) {
        None | Some("0") => false,
        Some("1") => true,
        _ => panic!("attfallback must be 0 or 1"),
    };
    { let (fw, bw, qw) = (f("fw", 1.0), f("bw", 1.0), f("qw", 1.0)); let sc = |l: &mut Lin, x: f64| l.wnd = ((l.wnd as f64 * x).round() as i32).max(1);
      if let Some(l) = m.fin.as_mut() { sc(l, fw) } for ly in m.layers.iter_mut() { sc(&mut ly.m2, bw); sc(&mut ly.ao, bw); sc(&mut ly.m1, qw); sc(&mut ly.qkv, qw) } }
    if wordcodec.is_some() || pieces.is_some() || m.context_vocab.is_some() {
        let mut counts=vec![1u32;v];
        for &id in tr { counts[id as usize]+=1; }
        let scale=f("ls",1.) / ((m.hw*64) as f64).sqrt();
        for (bias,&count) in m.hb.iter_mut().zip(&counts) {
            *bias=((f64::from(count)*v as f64 / (tr.len()+v) as f64).ln()/scale).round() as i32;
        }
        if let Some(path)=kv.get("tree") {
            assert!(m.fin.is_none() && !kv.contains_key("pairinit") && !kv.contains_key("negatives") && !kv.contains_key("dr"));
            let tree=tree_head::Tree::load(path,v,pieces.as_ref().unwrap().signature());
            tree.initialize(&counts,&mut m.hb,scale);
            if let Some(prior)=kv.get("treeprior").filter(|_|!kv.contains_key("load") && !kv.contains_key("bytewindows")) {
                assert!(m.embedding.lags.iter().all(|l|*l==0));
                tree.fit_pairs(&mut m,tr,&ends,prior.parse().unwrap(),3,&mut rng);
            }
            vocab_header.extend_from_slice(b"HTR1");vocab_header.extend_from_slice(&tree.signature.to_le_bytes());m.tree=Some(tree);
        }
    }
    if let Some(path)=kv.get("unaryinit").filter(|_|!kv.contains_key("load") && !kv.contains_key("contextwindows")) {
        unary_init::fit(&mut m,tr,path,f("codecost",0.),kv.contains_key("rowshift"));
    }
    if let Some(rounds) = kv.get("pairinit").filter(|_| !kv.contains_key("load") && !kv.contains_key("bytewindows") && !kv.contains_key("contextwindows")) {
        assert!(wordcodec.is_some() || pieces.is_some() || m.context_vocab.is_some(), "pair initialization requires a vocabulary");
        pair_init::fit(&mut m, tr, &ends, rounds.parse().expect("positive pairinit rounds"), &mut rng);
    }
    if let Some(path)=kv.get("teacherinit") {
        distill::initialize(&mut m,path,wordcodec.as_ref().unwrap().signature);
    }
    let teacher=kv.get("teacher").map(|path|distill::Windows::load(path,&m,wordcodec.as_ref().unwrap().signature,f("teachstrength",96.) as i32));
    let teach_period=kv.get("teachperiod").map_or(4,|n|n.parse::<usize>().unwrap());
    assert!(teach_period>0);
    let mut vr = Rng(1234);
    let nval = kv.get("valwindows").map_or(256, |v| v.parse().expect("invalid valwindows"));
    assert!(nval > 0);
    let fit_only = kv.contains_key("fitonly");
    let val: Vec<usize> = (0..if standalone {0} else {nval}).map(|_| vr.below(va.len() - T - 1)).collect();
    if let Some(path) = kv.get("load") { m.load_weights(path.as_ref(), &vocab_header).expect("load model weights"); }
    if let Some(path) = kv.get("repack") {
        assert!(kv.contains_key("load"));
        let seed_layers = kv.get("seedlayers").map(|list| {
            list.split(',').map(|index| index.parse::<usize>().expect("invalid seedlayers index")).collect::<Vec<_>>()
        });
        m.write_weights(path.as_ref(), &vocab_header, kv.contains_key("compact"), init_seed, kv.contains_key("mixedseed"), seed_layers.as_deref()).expect("repack checkpoint");
        return;
    }
    if let Some(path)=kv.get("lexcal") {
        let codec=prose_codec::Codec::load(&kv["codec"]);
        let mut layer=lexical::Layer::load(&kv["lex"],codec.signature);
        lexical::calibrate(&m,&encode(&text),&mut layer,codec.signature,path);
        return;
    }
    if let Some(path)=kv.get("lexfit") {
        let codec=prose_codec::Codec::load(&kv["codec"]);
        assert!(kv.contains_key("load") && m.v==codec.symbols);
        lexical::fit(&m,&encode(&text),lexical::Shape::new(codec.symbols,codec.short),codec.signature,
                     kv["lexsteps"].parse().unwrap(),path,seed);
        return;
    }
    if standalone {
        m.gated_decode = kv.get("gatedecode").is_none_or(|v| v != "0")
            && matches!(m.rule, Rule::Gate) && m.d >= 512
            && m.layers.iter().all(|ly| [&ly.ao, &ly.m2].iter().all(|l| l.b.m.is_empty() && l.b.wi == l.xin));
        for layer in &mut m.layers {
            if matches!(m.rule, Rule::Gate) && m.attention_channels == 0 {
                layer.frozen = frozen_gates::Gates::compile(&layer.ao, d)
                    .zip(frozen_gates::Gates::compile(&layer.m2, d));
            }
        }
        m.self_attention_only = kv.contains_key("selfonly");
        prose::run(&m, &chars, &kv);
        return;
    }
    if let Some(windows) = kv.get("contextwindows") {
        let starts = if windows == "full" {
            (0..va.len() - T).step_by(T).collect::<Vec<_>>()
        } else {
            fs::read_to_string(windows).expect("read validation windows")
                .split_whitespace().map(|s| s.parse().expect("invalid start offset")).collect()
        };
        assert!(!starts.is_empty() && starts.iter().all(|&s| s < va.len() - T));
        let control = kv.get("fp4context").map(|path| {
            let dict = m.context_vocab.as_ref().expect("fp4context requires contexts");
            fp4_inference::Transformer::load_vocab(
                path, dict.signature, v, f("fp4d", 32.) as usize,
                f("fp4layers", 2.) as usize, f("fp4heads", 4.) as usize, Some(dict.len()),
            )
        });
        if control.is_none() && matches!(m.rule, Rule::Gate) && m.attention_channels == 0
            && !kv.contains_key("densegates")
        {
            for layer in &mut m.layers {
                layer.frozen = frozen_gates::Gates::compile(&layer.ao, d)
                    .zip(frozen_gates::Gates::compile(&layer.m2, d));
            }
        }
        let read_level = if kv.contains_key("bypass") { 0 } else { L };
        m.self_attention_only = kv.contains_key("selfonly");
        context_score::score(&m, control, va, &starts, kv.get("windowloss"), read_level, kv.get("levelsloss"), kv.get("contextcache").map_or(0, |n|n.parse().expect("invalid contextcache")));
        return;
    }
    if let Some(windows) = kv.get("bytewindows") {
        let bpe = pieces.as_ref().expect("bytewindows requires a tokenizer");
        let starts = if windows == "full" { (0..text.len()-cut-T).step_by(T).collect() }
            else { fs::read_to_string(windows).unwrap().split_whitespace().map(|s| s.parse::<usize>().unwrap()).collect::<Vec<_>>() };
        if let Some(path) = kv.get("fp4pieces") {
            let mut control = fp4_inference::Transformer::load(path, bpe.signature(), v, f("fp4d",32.) as usize,
                f("fp4layers",3.) as usize, f("fp4heads",4.) as usize);
            bpe.score_with(true, &text[cut..], &starts, kv.get("windowloss"), f("beam",1.) as usize,
                |ctx,probs| control.distribution(ctx,probs));
            return;
        }
        m.self_attention_only = kv.contains_key("selfonly");
        bpe.score(bos, &m, &text[cut..], &starts, kv.get("windowloss"), f("beam", 1.) as usize);
        return;
    }
    if kv.get("contextprobe").is_some_and(|v| v == "1") {
        assert!(kv.contains_key("load"), "contextprobe requires a trained checkpoint");
        context_probe::run(&m, va, kv.get("suffix").map_or(4, |s| s.parse().expect("suffix must be an integer")));
        return;
    }
    let full_windows = match kv.get("eval").map(String::as_str) {
        Some("full") => Some((0..va.len() - T).step_by(T).collect::<Vec<_>>()),
        None | Some("sample") => None,
        _ => panic!("eval must be sample or full"),
    };
    assert!(!kv.contains_key("windows") || kv.contains_key("infer"), "windows requires infer");
    if let Some(reps) = kv.get("infer") {
        m.self_attention_only = kv.contains_key("selfonly");
        let mut tape = m.tape();
        let starts = match kv.get("windows") {
            Some(path) => {
                assert!(full_windows.is_none(), "choose either eval=full or windows");
                let entries = fs::read_to_string(path).expect("read validation window offsets");
                let indices: Vec<usize> = entries
                    .split_whitespace()
                    .map(|s| s.parse().expect("invalid validation offset"))
                    .collect();
                assert!(!indices.is_empty() && indices.iter().all(|&i| i < va.len() - T));
                indices
            }
            None => full_windows.unwrap_or_else(|| val.clone()),
        };
        if let Some(path) = kv.get("joint") {
            let gates = bintrain::suffix::Model::load(path);
            assert_eq!(gates.vocab, chars);
            let shares: Vec<_> = s("shares", "0.1").split(',')
                .map(|v| v.parse().expect("invalid transformer share")).collect();
            if let Some(prompt) = kv.get("prompt") {
                assert_eq!(shares.len(), 1);
                joint::generate(&m, &gates, prompt, f("generate", 200.0) as usize, shares[0]);
                return;
            }
            let bench = f("jointbench", 0.0) as usize;
            assert!(bench == 0 || shares.len() == 1);
            if kv.get("development").is_some_and(|v| v == "1") {
                assert!(kv.contains_key("ntr"));
                let held = &all_train[tr.len()..];
                let windows = (0..held.len() - T).step_by(T).collect::<Vec<_>>();
                joint::score(&m, &gates, held, &windows, &shares, bench);
            } else {
                joint::score(&m, &gates, va, &starts, &shares, bench);
            }
            return;
        }
        if let Some(path) = kv.get("windowloss") {
            use std::io::Write;
            let mut out=std::io::BufWriter::new(fs::File::create(path).unwrap());
            for &i in &starts {
                m.forward(&va[i..i+T], &mut tape, 0.0, &mut Rng(0), &mut [0;2*L]);
                let loss=m.head_loss(&mut tape,L,&va[i+1..=i+T],None)/T as f64;
                writeln!(out,"{i} {loss:.9}").unwrap();
            }
        }
        let loss = vloss(&m, std::slice::from_mut(&mut tape), va, &starts);
        let time = inference_time(&m, &mut tape, va, &val, reps.parse().unwrap());
        println!("validation {loss:.5} logits_us_tok {time:.3}");
        return;
    }
    if let Some(k) = kv.get("negatives") {
        let count:usize = k.parse().unwrap();
        assert!(count>0 && (pieces.is_some() || wordcodec.is_some()));
        m.noise = Some(head::Noise::new(count,tr,v));
    }
    if let Some(path) = kv.get("softtargets") {
        assert!(m.noise.is_none() && m.tree.is_none() && !standalone);
        let dict = context_vocab::ContextVocab::load(&kv["softdict"], &chars);
        m.soft = Some(soft_targets::Teacher::load(path, dict, m.v, f("softmix", 0.9)));
    }
    m.recall_strength=kv.get("recall").map_or(0,|v|v.parse().unwrap());
    assert!((0..=4096).contains(&m.recall_strength));
    m.rank_fallback=kv.get("rankfallback").is_some_and(|v|v=="1");
    assert!(!m.rank_fallback || m.attention_fallback);
    let qkv_budget=kv.get("qkvbudget").is_some_and(|v|v=="1");
    let frozen_head=kv.get("freezehead").is_some_and(|v|v=="1");
    let frozen_body=kv.get("freezebody").is_some_and(|v|v=="1");
    let body_only=kv.get("bodyonly").is_some_and(|x|x=="1");
    assert!(!body_only || kv.get("opt").is_none_or(|opt|opt!="eggroll"), "bodyonly requires vote training");
    let frozen_emb = body_only || kv.get("freezeemb").is_some_and(|v| v=="1");
    let repeat = kv.get("repeatperiod").map(|value| {
        let period: usize = value.parse().unwrap();
        assert!(period > 0 && loc == 0 && m.noise.is_some() && m.fin.is_none() && m.tree.is_none() && teacher.is_none());
        (repeated_piece::Repetitions::new(tr,wordcodec.as_ref().expect("repeatperiod requires wordcodec")), period)
    });
    let rotate = kv.get("rotateblocks").is_some_and(|value| value == "1");
    assert!(!rotate || (L > 0 && frozen_emb && loc == 0 && !kv.get("opt").is_some_and(|opt| opt == "eggroll")),
        "rotateblocks requires a frozen embedding and terminal LM loss");
    let rotate_count = kv.get("rotatecount").map_or(L, |value| {
        let count: usize = value.parse().expect("invalid number of rotating blocks");
        assert!(
            rotate && (1..=L).contains(&count),
            "rotatecount requires rotateblocks and a block count between 1 and {L}"
        );
        count
    });
    let training_swaps = kv.get("trainswaps").map(|path| {
        assert!(rotate && m.fin.is_none() && m.tree.is_none() && frozen_head && repeat.is_none() && teacher.is_none());
        let pairs = block_search::decode_pairs(fs::read(path).expect("read paired training windows"), m.v);
        assert!(!pairs.is_empty(), "paired training requires counterfactual windows");
        pairs
    });
    let mut block_search = kv.get("blockverify").map(|value| {
        assert!(rotate && frozen_head && frozen_emb && m.fin.is_none() && m.skip.is_none() && !bos);
        let replay = kv.get("verifyreplay").map_or_else(Vec::new, |path| fs::read(path).expect("read verification replay"));
        assert!(m.tree.is_none() && ends.len()==1, "block verification needs one continuous corpus and a categorical head");
        let swaps = kv.get("verifyswaps").map_or_else(Vec::new, |path| fs::read(path).expect("read paired verification windows"));
        block_search::Search::new(value.parse().expect("blockverify window count"), seed, replay, swaps, m.v)
    });
    let mut acc = m.gradient_storage(!frozen_emb); let ntens = acc.len();
    let mut es = kv.get("opt").filter(|v| *v == "eggroll").map(|_| eggroll::Search {
        pairs: f("pairs", 8.0) as usize, stride: f("stride", 8.0) as usize, rng: Rng(seed ^ 0x5e1ec7),
    });
    let mut optimizer = if es.is_none() { optimizer::Optimizer::new(&kv, ntens) } else { None };
    let mut previous_votes: Vec<_> = acc.iter().enumerate().map(|(id, a)| {
        optimizer.as_ref().filter(|o| o.needs_metric() && o.applies(id) && m.bits(id).is_some())
            .map(|_| vec![0; a.len()])
    }).collect();
    let weight_bits: usize = (0..ntens).filter_map(|id| m.bits(id).map(|b| 64 * (b.w.len() + b.m.len()))).sum();
    let hyst_p = f("hyst", 1.0) as usize; let rown = f("rown", 0.0) as usize; let ldec = f("ldec", 1.0);
    let mut conf: Vec<Vec<u8>> = if hyst_p > 1 && es.is_none() {
        acc.iter().map(|a| vec![1u8; a.len()]).collect()
    } else { Vec::new() };
    let (ver, vg, vtol, vmin) = (f("ver", 0.0) as usize, f("vg", 1.0) as usize, f("vtol", 0.0), f("vmin", 3.0) as usize); let (mut vacc, mut vrej) = (0usize, 0usize);
    let mut tapes: Vec<Tape> = (0..threads).map(|worker| { let mut tape=m.tape(); tape.head_rng=Rng(7523 + worker as u64); tape }).collect();
    let mut grads: Vec<Grad> = (0..if es.is_some() { 0 } else { threads }).map(|_| m.gradient_storage(!frozen_emb)).collect();

    let (mut st_log, mut train, mut vals, mut secs_at, mut flips_out) = (vec![], vec![], vec![], vec![], vec![]);
    let (t0, mut run, mut nrun, mut nflip, mut train_secs, mut par_secs) = (Instant::now(), 0.0, 0usize, 0u64, 0.0, 0.0);
    let write = |st: &Vec<usize>, train: &Vec<f64>, vals: &Vec<f64>, secs_at: &Vec<f64>, flips: &Vec<f64>, extra: &str, done: bool| {
        let js = |x: &Vec<f64>| format!("[{}]", x.iter().map(|v| if v.is_nan() { "null".to_string() } else { format!("{:.5}", v) }).collect::<Vec<_>>().join(","));
        let o = format!("{{\"rep\":\"binwa\",\"weight_bits\":{weight_bits},\"batch\":{bsz},\"threads\":{threads},\"layers\":{L},\"heads\":{H},\"mh\":{MH},\"rule\":\"{}\",\"seed\":{},\"d\":{},\"method\":\"{}\",\"steps\":{:?},\"train\":{},\"val\":{},\"secs_at\":{},\"flips\":{},\"levels\":2,\"done\":{}{}}}",
            rule_s, seed, d, method, st, js(train), js(vals), js(secs_at), js(flips), done, extra);
        fs::create_dir_all(&outdir).unwrap(); let p = format!("{}/binwa_{}_{}_{}_{}.json", outdir, rule_s, d, seed, method);
        fs::write(format!("{p}.tmp"), o).unwrap(); fs::rename(format!("{p}.tmp"), p).unwrap();
    };
    let evalv = |m: &Model, tapes: &mut Vec<Tape>, noise: f64| -> (f64, Vec<f64>) {
        let chunk = (nval + threads - 1) / threads;
        let res: Vec<(f64, [u64; 2 * L])> = std::thread::scope(|sc| {
            let hs: Vec<_> = tapes.iter_mut().zip(val.chunks(chunk)).enumerate().map(|(ti, (tp, part))| sc.spawn(move || {
                let (mut tot, mut fl, mut nr) = (0.0, [0u64; 2 * L], Rng(7 + ti as u64));
                for &st in part { let toks = &va[st..st + T + 1]; m.forward(toks, tp, noise, &mut nr, &mut fl); tot += m.head_loss(tp, EVL.load(std::sync::atomic::Ordering::Relaxed), &toks[1..], None) }
                (tot, fl)
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let nt = (nval * T) as f64;
        (res.iter().map(|r| r.0).sum::<f64>() / nt, (0..2 * L).map(|i| res.iter().map(|r| r.1[i]).sum::<u64>() as f64 / (nt * m.d as f64)).collect())
    };

    #[cfg(feature = "gpu")]
    let use_gpu = kv.get("gpu").is_some_and(|v| v != "0");
    #[cfg(not(feature = "gpu"))]
    let use_gpu = {
        assert!(!kv.get("gpu").is_some_and(|v| v != "0"), "rebuild bintrain with --features gpu to use gpu=1");
        false
    };
    #[cfg(feature = "gpu")]
    let gpu_verify = f("gpuverify", 0.0) as usize;
    #[cfg(feature = "gpu")]
    let gpu_vstarts: Vec<usize> = (0..gpu_verify).map(|_| rng.below(tr.len() - T - 1)).collect();
    #[cfg(feature = "gpu")]
    let mut gpu_rate_mult = [1.0f64; L];
    #[cfg(feature = "gpu")]
    let (mut gpu_acc, mut gpu_rej) = (0usize, 0usize);
    #[cfg(feature = "gpu")]
    let mut gpu_tr = if use_gpu {
        let g = gpu::Trainer::new(&m, bsz.max(nval.min(64)).max(gpu_verify.min(64)));
        if kv.get("gpucheck").is_some_and(|v| v != "0") {
            let mut g_chk = g;
            let (cpu_vl, _) = evalv(&m, &mut tapes, 0.0);
            let gpu_vl = g_chk.eval(&m, va, &val);
            let diff = (cpu_vl - gpu_vl).abs();
            eprintln!("gpucheck: cpu_val={cpu_vl:.6} gpu_val={gpu_vl:.6} diff={diff:.2e}");
            assert!(diff < 1e-4, "GPU/CPU forward parity failed: diff={diff}");
            Some(g_chk)
        } else {
            Some(g)
        }
    } else {
        None
    };

    for step in 0..=steps {
        if step % ev == 0 || step == steps {
            #[cfg(feature = "gpu")]
            let (vl, fl) = if let Some(g) = &mut gpu_tr {
                (g.eval(&m, va, &val), vec![0.0; 2 * L])
            } else {
                evalv(&m, &mut tapes, 0.0)
            };
            #[cfg(not(feature = "gpu"))]
            let (vl, fl) = evalv(&m, &mut tapes, 0.0);
            if DBG.load(std::sync::atomic::Ordering::Relaxed) > 0 { for l in 0..L { let v: Vec<u64> = (0..3).map(|i| GS[l * 3 + i].swap(0, std::sync::atomic::Ordering::Relaxed)).collect(); eprintln!("  signal entering block {l}: mean|g| {:.1} nonzero {:.3} saturated {:.4}", v[0] as f64 / v[1].max(1) as f64, v[1] as f64 / (ev * bsz * T * d) as f64, v[2] as f64 / v[1].max(1) as f64) } }
            if step == steps && !fit_only {
                #[cfg(feature = "gpu")]
                if let Some(g) = &gpu_tr { g.download(&mut m); }
                let mut o = String::new(); for lv in 0..=L { EVL.store(lv, std::sync::atomic::Ordering::Relaxed); o += &format!(" {:.3}", evalv(&m, &mut tapes, 0.0).0) } EVL.store(L, std::sync::atomic::Ordering::Relaxed); println!("loss reading the stream after each block:{o}");
            }
            st_log.push(step); train.push(if nrun > 0 { run / nrun as f64 } else { f64::NAN }); vals.push(vl); secs_at.push(t0.elapsed().as_secs_f64()); flips_out = fl;
            if ver > 0 { eprintln!("verify: accepted {vacc} rejected {vrej} groups"); vacc = 0; vrej = 0 }
            eprintln!("step {step} {:.0}s train {:.4} val {:.4} flips/step {:.0}", t0.elapsed().as_secs_f64(), train[train.len() - 1], vl, nflip as f64 / nrun.max(1) as f64);
            run = 0.0; nrun = 0; nflip = 0;
            write(&st_log, &train, &vals, &secs_at, &flips_out, "", false);
            if step == steps { break }
        }
        let ts = Instant::now();
        let starts: Vec<usize> = (0..bsz).map(|_| loop {
            let start=rng.below(tr.len()-T-1);
            if ends.len()==1 || ends.iter().all(|&end| end<=start || start+T<end) {break start;}
        }).collect();
        if rotate {
            m.active_layer = Some(L - 1 - step % rotate_count);
        }
        #[cfg(feature = "gpu")]
        if let Some(g) = &mut gpu_tr {
            let prog = step as f64 / steps as f64;
            let sched = rend + (1.0 - rend) * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
            let use_rn = rown as i32;
            let accum = (f("accum", 1.0) as usize).max(1);
            let do_upd = (step + 1) % accum == 0;
            let (loss, flips) = if gpu_verify > 0 {
                let li = m.active_layer.expect("gpuverify requires rotateblocks=1");
                let before = g.eval(&m, tr, &gpu_vstarts);
                g.snapshot_layer(li);
                let mult = gpu_rate_mult[li];
                let (loss, flips) = g.step(
                    &m,
                    tr,
                    &starts,
                    dec,
                    r0 * sched * mult,
                    rb * sched * mult,
                    f("headrate", r0) * sched,
                    qkv_budget,
                    frozen_emb,
                    frozen_head,
                    frozen_body,
                    Some(li),
                    use_rn,
                    do_upd,
                );
                let after = g.eval(&m, tr, &gpu_vstarts);
                if after < before {
                    gpu_acc += 1;
                    gpu_rate_mult[li] = (mult * 1.15).min(4.0);
                    (loss, flips)
                } else {
                    g.restore_layer(li);
                    gpu_rej += 1;
                    gpu_rate_mult[li] = (mult * 0.5).max(0.02);
                    (loss, 0)
                }
            } else {
                g.step(
                    &m,
                    tr,
                    &starts,
                    dec,
                    r0 * sched,
                    rb * sched,
                    f("headrate", r0) * sched,
                    qkv_budget,
                    frozen_emb,
                    frozen_head,
                    frozen_body,
                    m.active_layer,
                    use_rn,
                    do_upd,
                )
            };
            run += loss;
            nrun += 1;
            nflip += flips;
            train_secs += ts.elapsed().as_secs_f64();
            continue;
        }
        let _ = use_gpu;
        for (previous, a) in previous_votes.iter_mut().zip(&acc) {
            if let Some(buffer) = previous { buffer.copy_from_slice(a); }
        }
        if let Some(search) = &mut es {
            let schedule = rend + (1.0-rend)*0.5*(1.0+(std::f64::consts::PI*step as f64/steps as f64).cos());
            let (loss, flips) = search.step(&mut m, &mut tapes, tr, &starts, &mut acc, dec, r0*schedule, rb*schedule);
            nrun += 1; run += loss; nflip += flips as u64; train_secs += ts.elapsed().as_secs_f64();
            continue;
        }
        let active_layer = m.active_layer;
        let inactive = |id: usize| (3..3+9*L).contains(&id) && active_layer.is_some_and(|active| (id-3)/9 != active);
        let chunk = (bsz + threads - 1) / threads; let mr = &m;
        let defer = m.deferred(); let isdef: Vec<bool> = (0..ntens).map(|i| defer.iter().any(|d| d.0 == i)).collect(); let isd = &isdef;
        let guide=teacher.as_ref();
        let repeats=repeat.as_ref();
        let swaps = training_swaps.as_deref();
        let res: Vec<(f64, HashMap<usize, Rec>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = tapes.iter_mut().zip(grads.iter_mut()).zip(starts.chunks(chunk)).map(|((tp, gr), part)| sc.spawn(move || {
                for (i, g) in gr.iter_mut().enumerate() { if !isd[i] { g.fill(0) } }
                let l = part.iter().map(|&st| {
                    if let Some(records) = swaps.filter(|_| st%3==0) {
                        let num_pairs = records.len()/(2*(T+1));
                        let pair = st/6%num_pairs;
                        let side = st/3%2;
                        let start = (2*pair+side)*(T+1);
                        let foil = records[(2*pair+1-side)*(T+1)+T];
                        return mr.train_guided(&records[start..start+T+1], tp, gr, loc, None, Some(foil));
                    }
                    if let Some((examples,period))=repeats.filter(|(_,period)| st % period == 0) {
                        let (seq, foil) = examples.example(tr, st / period);
                        return mr.train_guided(&seq,tp,gr,loc,None,Some(foil));
                    }
                    if let Some(g)=guide.filter(|_|st%teach_period==0){
                        let (seq,targets,strength)=g.window(st/teach_period);
                        return mr.train_guided(seq,tp,gr,loc,Some((targets,strength)),None);
                    }
                    let sequence = &tr[st..st + T + 1];
                    if bos && st % 2 == 0 {
                        let mut tokens: [u16; T + 1] = sequence.try_into().unwrap();
                        tokens[0] = v as u16;
                        mr.train_seq(&tokens, tp, gr, loc)
                    } else { mr.train_seq(sequence, tp, gr, loc) }
                }).sum::<f64>(); (l, take_recs())
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let loss: f64 = res.iter().map(|r| r.0).sum();
        let _t4 = Tm(4, Instant::now());
        for &(wid, tid, addr, rows, nb) in &defer {
            if inactive(wid) { continue; }
            let recs: Vec<&Rec> = res.iter().filter_map(|r| r.1.get(&addr)).collect();
            let th = row_votes(&recs, rows, nb, &mut acc[wid], dec, threads);
            for (g, t) in grads[0][tid].iter_mut().zip(th) { *g += t }
        }
        drop(res); drop(_t4); let _t5 = Tm(5, Instant::now());
        run += loss / (bsz * T) as f64; nrun += 1; par_secs += ts.elapsed().as_secs_f64();
        // Boolean optimizer: accumulate votes with decay; the strongest votes against a bit flip it and reset its counter.
        let prog = step as f64 / steps as f64; let hyst = hyst_p; let sched = rend + (1.0 - rend) * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        let nused = starts.chunks(chunk).count();
        let vstarts: Vec<usize> = (0..ver).map(|_| rng.below(tr.len() - T - 1)).collect(); let mut vbase = f64::NAN;
        let before_flips = nflip;
        let proposal = block_search.as_mut().filter(|_| !frozen_body)
            .map(|s| s.propose(&mut m, &mut tapes, tr, active_layer.unwrap()));
        for id in 0..ntens {
            if inactive(id) { continue; }
            if (frozen_emb && id == 0) || (body_only && id < 3) || (frozen_head && (1..=2).contains(&id)) || (frozen_body && (3..3+9*L).contains(&id)) {
                continue;
            }
            let a = &mut acc[id];
            let big = a.len() > 1 << 16 && threads > 1; let pc = if big { a.len().div_ceil(threads) } else { a.len().max(1) };
            let gs = &grads[..nused];
            let upd = |off: usize, ac: &mut [i32]| { if isdef[id] { return } for x in ac.iter_mut() { *x -= *x >> dec } for g in gs { for (x, &y) in ac.iter_mut().zip(&g[id][off..]) { *x = x.wrapping_add(y) } } };
            if big { std::thread::scope(|sc| { for (ci, ac) in a.chunks_mut(pc).enumerate() { let upd = &upd; sc.spawn(move || upd(ci * pc, ac)); } }) } else { upd(0, a) }
            if let Some(b) = m.bits(id) {
                let lf = if id >= 3 && id < 3 + 9 * L { ldec.powi((L - (id - 3) / 9 - 1) as i32) } else { 1.0 };
                let flip_rate=if id==1 {f("headrate",r0)}else{r0};
                let k = ((a.len() as f64 * flip_rate * sched * lf).ceil() as usize).max(1);
                if qkv_budget && (3..3+9*L).contains(&id) && (id-3)%9==0 {
                    nflip+=routing::update(b,a,k) as u64;
                    continue;
                }
                if let Some(opt) = optimizer.as_mut().filter(|o| o.applies(id)) {
                    if let Some(previous) = &previous_votes[id] { opt.observe(id, a, previous, dec, b.nb()); }
                    nflip += opt.update(id, b, a, k) as u64;
                    continue;
                }
                let sub = if a.len() > 1 << 14 { 8 } else { 1 }; let k = (k / sub).max(1); // threshold from a subsample of the votes
                // optional per-row normalisation: score each vote relative to its row's mean vote size, so quiet neurons also learn
                let nb = b.nb();
                if rown == 0 && hyst <= 1 && b.m.is_empty() {
                    let mut sc: Vec<i32> = a.iter().zip(&b.s).step_by(sub).map(|(&x, &s)| if s > 0 { x } else { x.saturating_neg() }).filter(|&x| x > 0).collect();
                    if sc.is_empty() { continue }
                    let tau = if sc.len() > k { let i = sc.len() - k; *sc.select_nth_unstable(i).1 } else { 1 };
                    let find = |off: usize, ac: &[i32], bs: &[i8]| -> Vec<usize> { ac.iter().zip(bs).enumerate().filter(|(_, (&x, &s))| (if s > 0 { x } else { x.saturating_neg() }) >= tau).map(|(i, _)| off + i).collect() };
                    let hits: Vec<usize> = if big { std::thread::scope(|sc| { let hs: Vec<_> = a.chunks(pc).zip(b.s.chunks(pc)).enumerate().map(|(ci, (ac, bs))| { let find = &find; sc.spawn(move || find(ci * pc, ac, bs)) }).collect(); hs.into_iter().flat_map(|h| h.join().unwrap()).collect() }) } else { find(0, a, &b.s) };
                    if ver > 0 && id >= vmin {
                        // informed forward-only check: votes propose the flips, a real forward pass on fresh sequences decides whether each group stays
                        if vbase.is_nan() { vbase = vloss(&m, &mut tapes, &tr, &vstarts) }
                        let ng = vg.min(hits.len()).max(1); let gl = hits.len().div_ceil(ng).max(1);
                        for grp in hits.chunks(gl) {
                            for &i in grp { a[i] = 0; m.bits(id).unwrap().flip(i) }
                            let nl = vloss(&m, &mut tapes, &tr, &vstarts);
                            if nl < vbase + vtol { vbase = nl; nflip += grp.len() as u64; vacc += 1 } else { for &i in grp { m.bits(id).unwrap().flip(i) } vrej += 1 }
                        }
                        continue
                    }
                    for i in hits { a[i] = 0; b.flip(i); nflip += 1 }
                    if ver > 0 { vbase = f64::NAN }
                    continue
                }
                let sv: Vec<i32> = if rown > 0 { let mut v = vec![0i32; a.len()]; for (vr, ar) in v.chunks_mut(nb).zip(a.chunks(nb)) { let mn = (ar.iter().map(|&x| (x as i64).abs()).sum::<i64>() / nb as i64 + 1) as i64; for (o, &x) in vr.iter_mut().zip(ar) { *o = ((x as i64 * 1024) / mn).clamp(-(1 << 30), 1 << 30) as i32 } } v } else { a.clone() };
                let mut sc: Vec<i32> = sv.iter().zip(&b.s).step_by(sub).map(|(&x, &s)| if s > 0 { x } else if s < 0 { x.saturating_neg() } else { x.saturating_abs() }).filter(|&x| x > 0).collect();
                if sc.is_empty() { continue }
                let tau = if sc.len() > k { let i = sc.len() - k; *sc.select_nth_unstable(i).1 } else { 1 };
                let tern = !b.m.is_empty();
                for i in 0..a.len() { let x = if b.s[i] > 0 { sv[i] } else if b.s[i] < 0 { sv[i].saturating_neg() } else { sv[i].saturating_abs() }; if x >= tau { let neg = a[i] > 0; a[i] = 0; if tern { b.step(i, !neg); nflip += 1 } else if hyst <= 1 { b.flip(i); nflip += 1 } else { let c = &mut conf[id][i]; if *c <= 1 { b.flip(i); nflip += 1; *c = 1 } else { *c -= 1 } } }
                    else if hyst > 1 && x <= -tau { a[i] = 0; let c = &mut conf[id][i]; if (*c as usize) < hyst { *c += 1 } } }
            } else {
                let k = ((a.len() as f64 * rb * sched).ceil() as usize).max(1);
                let mut sc: Vec<i32> = a.iter().map(|x| x.saturating_abs()).filter(|&x| x > 0).collect();
                if sc.is_empty() { continue }
                let tau = if sc.len() > k { let i = sc.len() - k; *sc.select_nth_unstable(i).1 } else { 1 };
                let t = m.ints(id);
                for i in 0..a.len() { if a[i].saturating_abs() >= tau { t[i] -= a[i].signum(); a[i] = 0 } }
            }
        }
        if let (Some(search), Some(proposal)) = (&mut block_search, proposal) {
            if !search.accept(&mut m, &mut tapes, tr, proposal) { nflip = before_flips; }
        }
        train_secs += ts.elapsed().as_secs_f64();
    }
    #[cfg(feature = "gpu")]
    if let Some(g) = &gpu_tr {
        if gpu_verify > 0 {
            eprintln!("gpuverify: accepted {gpu_acc}, rejected {gpu_rej}");
        }
        g.download(&mut m);
    }
    if let Some(search) = &block_search {
        eprintln!("verified layer proposals: {} accepted, {} rejected", search.accepted, search.rejected);
    }
    if let Some(rounds) = kv.get("fitgates") {
        gate_fit::fit(&mut m, tr, rounds.parse().unwrap(), f("fitwindows", 2048.) as usize);
        *vals.last_mut().expect("final validation point") = evalv(&m, &mut tapes, 0.).0;
        *secs_at.last_mut().expect("final elapsed time") = t0.elapsed().as_secs_f64();
    }
    if let Some(windows) = kv.get("fitresidual") {
        let fit_start = Instant::now();
        let options = residual_fit::Options {
            windows: windows.parse().expect("invalid residual window count"),
            threads,
            held: [
                kv.get("held0").expect("fitresidual requires held0"),
                kv.get("held1").expect("fitresidual requires held1"),
            ],
            penalty: f("codecost", 0.),
            shift: kv.contains_key("rowshift"),
            centered: kv.contains_key("centerhidden"),
            features: kv.contains_key("fitfeatures"),
            debias: kv.contains_key("rowdebias"),
            fit_lanes: kv.contains_key("fitlanes"),
            cost: f("gatecost", 0.),
            gate_limit: kv.get("gatelimit").map_or(usize::MAX, |n| n.parse().expect("invalid gate limit")),
            local_stages: kv.contains_key("localstages"),
            cache_slots: kv.get("fitcache").map_or(0, |n|n.parse().expect("invalid fitcache")),
        };
        residual_fit::fit(&mut m, tr, options);
        train_secs += fit_start.elapsed().as_secs_f64();
        let (loss, changes) = evalv(&m, &mut tapes, 0.);
        *vals.last_mut().unwrap() = loss;
        flips_out = changes;
        *secs_at.last_mut().unwrap() = t0.elapsed().as_secs_f64();
    }
    let probe = f("probe", 0.0) as usize;
    if probe > 0 {
        // Does the vote predict the true effect of a flip? Flip single weight bits and measure the real loss change on the same batch.
        let mut pr = Rng(4242); let ps: Vec<usize> = (0..64).map(|_| pr.below(tr.len() - T - 1)).collect();
        let lossf = |m: &Model, tp: &mut Tape| -> f64 { let mut fl = [0u64; 2 * L]; ps.iter().map(|&st| { let toks = &tr[st..st + T + 1]; m.forward(toks, tp, 0.0, &mut Rng(0), &mut fl); m.head_loss(tp, L, &toks[1..], None) }).sum::<f64>() / (64 * T) as f64 };
        FAST.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut g = m.grad(); for &st in &ps { m.train_seq(&tr[st..st + T + 1], &mut tapes[0], &mut g, 0); }
        let base = lossf(&m, &mut tapes[0]);
        for id in 0..ntens {
            let sv: Vec<i32> = match m.bits(id) { Some(b) => g[id].iter().zip(&b.s).map(|(&x, &s)| if s > 0 { x } else { -x }).collect(), None => continue };
            let mut ord: Vec<usize> = (0..sv.len()).collect(); ord.sort_unstable_by_key(|&i| -sv[i]);
            let st = |idx: &[usize], m: &mut Model, tp: &mut Tape| -> (f64, f64, f64) { let (mut good, mut sd, mut agree, mut nz0) = (0.0, 0.0, 0.0, 0.0);
                for &i in idx { m.bits(id).unwrap().flip(i); let dl = lossf(m, tp) - base; m.bits(id).unwrap().flip(i); if dl == 0.0 { nz0 += 1.0; continue } let _ = sd; good += (dl < 0.0) as i32 as f64; sd += dl; agree += ((dl < 0.0) == (sv[i] > 0)) as i32 as f64 }
                let n = (idx.len() as f64 - nz0).max(1.0); (good / n, nz0 / idx.len() as f64, agree / n) };
            let top = st(&ord[..probe.min(ord.len())], &mut m, &mut tapes[0]);
            let rnd: Vec<usize> = (0..probe).map(|_| pr.below(sv.len())).filter(|&i| sv[i] != 0).collect();
            let r = if rnd.is_empty() { (0.0, 0.0, 0.0) } else { st(&rnd, &mut m, &mut tapes[0]) };
            { // row-level: flip the m most-voted bits of one row together (a shift the size of the backward window), on the vote batch and on fresh sequences
                let nb = m.bits(id).unwrap().nb(); let rows = sv.len() / nb; let mut fr = Rng(777); let ps2: Vec<usize> = (0..64).map(|_| fr.below(tr.len() - T - 1)).collect();
                let lossg = |m: &Model, tp: &mut Tape, ps: &[usize]| -> f64 { let mut fl = [0u64; 2 * L]; ps.iter().map(|&st| { let toks = &tr[st..st + T + 1]; m.forward(toks, tp, 0.0, &mut Rng(0), &mut fl); m.head_loss(tp, L, &toks[1..], None) }).sum::<f64>() / (64 * T) as f64 };
                let base2 = lossg(&m, &mut tapes[0], &ps2);
                for mm in [4usize, 16] {
                    let mut rs: Vec<(i64, usize, Vec<usize>)> = (0..rows).map(|r| { let mut ix: Vec<usize> = (r * nb..(r + 1) * nb).collect(); ix.sort_unstable_by_key(|&i| -sv[i]); ix.truncate(mm); (ix.iter().map(|&i| sv[i].max(0) as i64).sum(), r, ix) }).collect();
                    rs.sort_unstable_by_key(|x| -x.0); rs.truncate(probe.min(100));
                    let (mut a, mut b, mut n) = (0.0, 0.0, 0.0);
                    for (_, _, ix) in &rs { for &i in ix { m.bits(id).unwrap().flip(i) } let d1 = lossg(&m, &mut tapes[0], &ps) - base; let d2 = lossg(&m, &mut tapes[0], &ps2) - base2; for &i in ix { m.bits(id).unwrap().flip(i) }
                        if d1 != 0.0 || d2 != 0.0 { n += 1.0; a += (d1 < 0.0) as i32 as f64; b += (d2 < 0.0) as i32 as f64 } }
                    eprintln!("rowprobe tensor {id:2} top-{mm} bits of a row together: lowers loss on vote batch {:.0}%, on fresh batch {:.0}% ({n} rows)", a / f64::max(n, 1.0) * 100.0, b / f64::max(n, 1.0) * 100.0);
                }
            }
            eprintln!("probe tensor {id:2} ({} bits): top-{probe} votes: {:.0}% of effective flips lower loss ({:.0}% no effect) | random bits: vote sign right {:.0}% ({:.0}% no effect)", sv.len(), top.0 * 100.0, top.1 * 100.0, r.2 * 100.0, r.1 * 100.0);
        }
        return
    }
    let ps = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2];
    let weights_path = format!("{outdir}/binwa_{rule_s}_{d}_{seed}_{method}.weights");
    m.write_weights(weights_path.as_ref(), &vocab_header,kv.contains_key("compact"),init_seed,kv.contains_key("mixedseed"),None).expect("save model weights");
    if fit_only {
        let extra = format!(",\"training_seconds\":{train_secs:.4}");
        write(&st_log, &train, &vals, &secs_at, &flips_out, &extra, true);
        return;
    }
    let nl: Vec<f64> = ps.iter().map(|&p| evalv(&m, &mut tapes, p).0).collect();
    let us_tok = inference_time(&m, &mut tapes[0], va, &val, 200);
    let mut fl = [0; 2 * L];
    let mut ctx: Vec<u16> = va[..T + 1].to_vec(); let mut sr = Rng(99); let mut sample = String::new(); let mut lg = vec![0.0; v];
    for _ in 0..300 {
        let n = ctx.len(); m.forward(&ctx[n - T..], &mut tapes[0], 0.0, &mut Rng(0), &mut fl);
        { let mut rb = [0u64; 64]; let x = m.readin(&tapes[0].xs, L, T - 1, &mut rb); m.logits(x, &mut lg); }
        let mx = lg.iter().cloned().fold(f64::MIN, f64::max); let pr: Vec<f64> = lg.iter().map(|x| (x - mx).exp()).collect();
        let mut x = sr.f() * pr.iter().sum::<f64>(); let mut c = 0; while c + 1 < v && x >= pr[c] { x -= pr[c]; c += 1 }
        ctx.push(c as u16); if let Some(b) = &pieces { sample.push_str(&String::from_utf8_lossy(&b.words[c])); } else { sample.push(chars[c] as char); }
    }
    let esc: String = sample.chars().map(|c| match c { '"' => "\\\"".to_string(), '\\' => "\\\\".to_string(), '\n' => "\\n".to_string(), c => c.to_string() }).collect();
    let ms_step = if steps == 0 { "null".to_owned() } else { format!("{:.2}", train_secs * 1e3 / steps as f64) };
    let extra = format!(",\"noise_p\":{:?},\"noise_loss\":{:?},\"sample\":\"{}\",\"secs\":{:.1},\"ms_step\":{ms_step},\"logits_us_tok\":{:.2}", ps, nl, esc, t0.elapsed().as_secs_f64(), us_tok);
    let extra = if es.is_some() {
        let bytes = acc.iter().map(|v| std::mem::size_of_val(v.as_slice())).sum::<usize>();
        format!("{extra},\"momentum_bytes\":{bytes}")
    } else { extra };
    let extra = match full_windows {
        Some(starts) => format!("{extra},\"full_val\":{:.5}", vloss(&m, &mut tapes, va, &starts)),
        None => extra,
    };
    write(&st_log, &train, &vals, &secs_at, &flips_out, &extra, true);
    if steps == 0 {
        eprintln!("no vote steps, through-logits us/token {us_tok:.2}");
        return;
    }
    eprintln!("vote z density {:.3}", NZ[0].load(std::sync::atomic::Ordering::Relaxed) as f64 / NZ[1].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64);
    eprintln!("ms/step (summed over threads): forward {:.1} train_seq-total {:.1} [back {:.1} vote-record {:.1}] | wall: row_votes {:.1} update+flip {:.1}", TM[0].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / steps as f64, (TM[0].load(std::sync::atomic::Ordering::Relaxed) + TM[3].load(std::sync::atomic::Ordering::Relaxed)) as f64 / 1e6 / steps as f64, TM[1].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / steps as f64, TM[2].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / steps as f64, TM[4].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / steps as f64, TM[5].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / steps as f64);
    if DBG.load(std::sync::atomic::Ordering::Relaxed) > 2 { let v: Vec<u64> = HZ.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect(); let t: u64 = v.iter().sum(); eprintln!("|z| bit-length histogram (0 = zero): {:?}", v.iter().map(|&x| (x as f64 / t as f64 * 1000.0).round() / 1000.0).collect::<Vec<_>>()); }
    eprintln!("parallel ms/step {:.2}", par_secs * 1e3 / steps as f64);
    eprintln!("ms/step {:.2}  through-logits us/token {:.2}", train_secs * 1e3 / steps as f64, us_tok);
}
