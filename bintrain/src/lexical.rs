//! Piece-level causal attention readout. Value and readout matrices use one
//! sign per weight. Positional heads read the last two pieces, a hard attention
//! head retrieves a successor by Hamming similarity to its predecessor, and
//! majority heads pool recent content values at two time scales.
use crate::{Model, Rng};
use std::{collections::VecDeque, fs, io::Write};

const HEADS: usize = 5;
const MEMORY: usize = 128;
const DIVISOR: f64 = 8.;
type Row = [u64; HEADS];

pub struct Shape {
    pub v: usize,
    pub short: usize,
}

impl Shape {
    pub fn new(v: usize, short: usize) -> Self {
        assert!(short < v && v < 256);
        Self { v, short }
    }
    fn pieces(&self) -> usize {
        self.short + (self.v - self.short) * self.v
    }
    fn outputs(&self) -> usize {
        self.v + (self.v - self.short) * self.v
    }
    fn first(&self, id: usize) -> usize {
        if id < self.short {
            id
        } else {
            self.short + (id - self.short) / self.v
        }
    }
    fn row(&self, prefix: Option<usize>, code: usize) -> usize {
        prefix.map_or(code, |p| self.v + (p - self.short) * self.v + code)
    }
}

pub struct History {
    past: VecDeque<usize>,
    prefix: Option<usize>,
    freq: Vec<u8>,
    first_freq: Vec<u8>,
}

impl History {
    pub fn new(shape: &Shape) -> Self {
        Self {
            past: VecDeque::with_capacity(MEMORY),
            prefix: None,
            freq: vec![0; shape.pieces()],
            first_freq: vec![0; shape.v],
        }
    }
    pub fn push(&mut self, shape: &Shape, code: usize) {
        let id = if let Some(p) = self.prefix.take() {
            shape.short + (p - shape.short) * shape.v + code
        } else if code < shape.short {
            code
        } else {
            self.prefix = Some(code);
            return;
        };
        if self.past.len() == MEMORY {
            let old = self.past.pop_front().unwrap();
            self.freq[old] -= 1;
            self.first_freq[shape.first(old)] -= 1;
        }
        self.past.push_back(id);
        self.freq[id] += 1;
        self.first_freq[shape.first(id)] += 1;
    }
    fn count(&self, s: &Shape, code: usize) -> u8 {
        self.prefix.map_or(self.first_freq[code], |p| {
            self.freq[s.short + (p - s.short) * s.v + code]
        })
    }
}

struct Hidden {
    signs: Row,
    sources: [[usize; 5]; HEADS],
    len: [usize; HEADS],
    exact: Option<usize>,
}
pub struct Layer {
    pub shape: Shape,
    gains: [[u64; 8]; 2],
    values: Vec<Row>,
    readout: Vec<Row>,
    // Repeated binary vote channels for "seen", "seen twice" and induction.
    copy: Vec<[u64; 3]>,
}

fn dot(a: u64, b: u64) -> i32 {
    64 - 2 * (a ^ b).count_ones() as i32
}
impl Layer {
    fn hidden(&self, hist: &History) -> Hidden {
        let sentinel = self.shape.pieces();
        let mut state = Hidden {
            signs: [0; HEADS],
            sources: [[sentinel; 5]; HEADS],
            len: [1; HEADS],
            exact: None,
        };
        let past = &hist.past;
        let n = past.len();
        let last = past.back().copied().unwrap_or(sentinel);
        let prev = n.checked_sub(2).map_or(sentinel, |i| past[i]);
        state.sources[0][0] = last;
        state.sources[1][0] = prev;
        let mut best = i32::MIN;
        for i in 1..n {
            let key = past[i - 1];
            let score = dot(self.values[last][0], self.values[key][0])
                + if key == last { 64 } else { 0 }
                + if i >= 2 && past[i - 2] == prev { 24 } else { 0 };
            if score >= best {
                best = score;
                state.sources[2][0] = past[i];
                state.exact = (key == last).then_some(past[i]);
            }
        }
        // Query-independent positional masks delimit two causal pooling heads.
        // Skip the most frequent pieces to give content words more votes.
        let mut k = 0;
        for &id in past.iter().rev().filter(|&&id| id >= 48) {
            if k < 5 {
                state.sources[3][k] = id;
            }
            if k % 5 == 0 {
                state.sources[4][k / 5] = id;
            }
            k += 1;
            if k == 25 {
                break;
            }
        }
        state.len[3] = k.clamp(1, 5);
        state.len[4] = k.div_ceil(5).max(1);
        for h in 0..HEADS {
            let ids = &state.sources[h][..state.len[h]];
            // A bit-sliced counter followed by a majority threshold.
            let (mut low, mut mid, mut high) = (0, 0, 0);
            for &id in ids {
                let x = self.values[id][h];
                let carry = low & x;
                low ^= x;
                high |= mid & carry;
                mid ^= carry;
            }
            state.signs[h] = match ids.len() {
                1 => low,
                2 | 3 => mid | high,
                4 | 5 => high | (mid & low),
                _ => unreachable!(),
            };
            // Resolve even ties using the most recent source.
            if ids.len() == 2 {
                state.signs[h] |= low & self.values[ids[0]][h];
            }
            if ids.len() == 4 {
                state.signs[h] |= mid & !low & self.values[ids[0]][h];
            }
        }
        state
    }
    fn flags(&self, hist: &History, state: &Hidden, code: usize) -> [bool; 3] {
        let n = hist.count(&self.shape, code);
        let exact = state.exact.is_some_and(|id| match hist.prefix {
            None => self.shape.first(id) == code,
            Some(p) => id == self.shape.short + (p - self.shape.short) * self.shape.v + code,
        });
        [n >= 1, n >= 2, exact]
    }
    fn features(&self, state: &Hidden, row: usize, flags: [bool; 3]) -> [i32; 8] {
        std::array::from_fn(|h| {
            if h < HEADS {
                dot(state.signs[h], self.readout[row][h])
            } else if flags[h - HEADS] {
                dot(self.copy[row][h - HEADS], !0)
            } else {
                0
            }
        })
    }
    fn score(&self, state: &Hidden, row: usize, flags: [bool; 3]) -> i32 {
        self.features(state, row, flags).iter().sum()
    }
    pub fn apply(&self, hist: &History, logits: &mut [f64], scale: f64) {
        let state = self.hidden(hist);
        for (code, out) in logits.iter_mut().enumerate() {
            let row = self.shape.row(hist.prefix, code);
            let features = self.features(&state, row, self.flags(hist, &state, code));
            // Each bit enables one tied copy of the corresponding readout.
            let residual: i32 = features
                .iter()
                .zip(self.gains[usize::from(hist.prefix.is_some())])
                .map(|(&x, mask)| x * mask.count_ones() as i32)
                .sum();
            *out += f64::from(residual) * scale / (DIVISOR * 16.);
        }
    }
    fn save(&self, path: &str, signature: u64) {
        let mut f = std::io::BufWriter::new(fs::File::create(path).unwrap());
        f.write_all(b"LXA2").unwrap();
        f.write_all(&signature.to_le_bytes()).unwrap();
        f.write_all(&[self.shape.v as u8, self.shape.short as u8])
            .unwrap();
        for mask in self.gains.iter().flatten() {
            f.write_all(&mask.to_le_bytes()).unwrap();
        }
        for w in self
            .values
            .iter()
            .flatten()
            .chain(self.readout.iter().flatten())
            .chain(self.copy.iter().flatten())
        {
            f.write_all(&w.to_le_bytes()).unwrap();
        }
        f.flush().unwrap();
    }
    pub fn load(path: &str, signature: u64) -> Self {
        let raw = fs::read(path).expect("read lexical attention layer");
        assert!(
            (raw.starts_with(b"LXA1") || raw.starts_with(b"LXA2"))
                && u64::from_le_bytes(raw[4..12].try_into().unwrap()) == signature
        );
        let shape = Shape::new(raw[12].into(), raw[13].into());
        let mut words = raw[14..].chunks_exact(8);
        assert!(words.remainder().is_empty());
        let mut next = || u64::from_le_bytes(words.next().unwrap().try_into().unwrap());
        let gains = if raw.starts_with(b"LXA2") {
            std::array::from_fn(|_| std::array::from_fn(|_| next()))
        } else {
            [[0xffff; 8]; 2]
        };
        let values = (0..=shape.pieces())
            .map(|_| std::array::from_fn(|_| next()))
            .collect();
        let readout = (0..shape.outputs())
            .map(|_| std::array::from_fn(|_| next()))
            .collect();
        let copy = (0..shape.outputs())
            .map(|_| std::array::from_fn(|_| next()))
            .collect();
        assert!(words.next().is_none());
        Self {
            shape,
            gains,
            values,
            readout,
            copy,
        }
    }
}

type Votes = [i8; 64];
fn signs(votes: &Votes) -> u64 {
    let mut out = 0;
    for (i, &x) in votes.iter().enumerate() {
        out |= u64::from(x >= 0) << i;
    }
    out
}
fn update(votes: &mut Votes, input: u64, grad: i16) -> u64 {
    for (b, wd) in votes.chunks_exact_mut(8).zip(input.to_le_bytes()) {
        for (i, x) in b.iter_mut().enumerate() {
            *x = (i16::from(*x) + if wd & (1 << i) != 0 { grad } else { -grad }).clamp(-120, 120)
                as i8;
        }
    }
    signs(votes)
}

pub fn fit(
    model: &Model,
    codes: &[u16],
    shape: Shape,
    signature: u64,
    steps: usize,
    dest: &str,
    seed: u64,
) {
    let mut rng = Rng(seed);
    let mut init = || {
        std::array::from_fn::<_, HEADS, _>(|_| {
            std::array::from_fn::<_, 64, _>(|_| rng.below(63) as i8 - 31)
        })
    };
    let mut vv: Vec<_> = (0..=shape.pieces()).map(|_| init()).collect();
    let mut ov: Vec<_> = (0..shape.outputs()).map(|_| init()).collect();
    let mut copy_votes = vec![[0i32; 3]; shape.outputs()];
    let mut layer = Layer {
        gains: [[0xffff; 8]; 2],
        values: vv.iter().map(|r| r.map(|v| signs(&v))).collect(),
        readout: ov.iter().map(|r| r.map(|v| signs(&v))).collect(),
        copy: vec![[0xffffffff; 3]; shape.outputs()],
        shape,
    };
    let s = &layer.shape;
    let dict = model.context_vocab.as_ref().unwrap();
    let v = s.v;
    let mut cdf = vec![0f32; dict.len() * v];
    let mut logits = vec![0.; v];
    for (r, row) in cdf.chunks_exact_mut(v).enumerate() {
        model.logits(model.emb.row(r), &mut logits);
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.;
        for (cell, &x) in row.iter_mut().zip(&logits) {
            total += (x - max).exp();
            *cell = total as f32;
        }
        for x in &mut *row {
            *x /= total as f32;
        }
        row[v - 1] = 1.;
    }
    // codes is a fresh tokenization starting at a piece boundary. Fit only
    // on the final tenth, excluded from base counts and gate fitting.
    let mut boundaries = vec![];
    let mut i = 0;
    while i < codes.len() {
        if i >= codes.len() * 9 / 10 {
            boundaries.push(i);
        }
        i += 1 + usize::from(usize::from(codes[i]) >= s.short);
    }
    assert_eq!(i, codes.len());
    assert!(boundaries.len() > 2 * MEMORY);
    const K: usize = 8;
    let mut processed = 0;
    while processed < steps {
        let word = rng.below(boundaries.len() * 9 / 10 - 2 * MEMORY);
        let mut hist = History::new(s);
        for &x in &codes[boundaries[word]..boundaries[word + MEMORY]] {
            hist.push(s, x.into());
        }
        for p in boundaries[word + MEMORY]..boundaries[word + 2 * MEMORY] {
            let real = usize::from(codes[p]);
            let state = layer.hidden(&hist);
            let id = dict.row(&codes[p - 8..p], 7);
            let noise = &cdf[id * v..(id + 1) * v];
            let candidates = std::array::from_fn::<_, K, _>(|k| {
                if k == 0 {
                    real
                } else {
                    let draw = rng.f() as f32;
                    noise.partition_point(|&x| x <= draw).min(v - 1)
                }
            });
            let flags = candidates.map(|c| layer.flags(&hist, &state, c));
            let rows = candidates.map(|c| s.row(hist.prefix, c));
            let scores = std::array::from_fn::<_, K, _>(|k| {
                (f64::from(layer.score(&state, rows[k], flags[k])) * model.logit_scale() / DIVISOR)
                    .exp()
            });
            let z = scores.iter().sum::<f64>();
            let mut grads = [0i16; K];
            for k in 1..K {
                grads[k] = -(scores[k] / z * 12.).round() as i16;
                grads[0] -= grads[k];
            }
            // Integer straight-through votes. Credit the output signs that
            // were actually used in this forward pass before updating them.
            let mut dv = [[0i16; 64]; HEADS];
            for k in 0..K {
                let grad = grads[k];
                if grad == 0 {
                    continue;
                }
                let row = rows[k];
                for h in 0..HEADS {
                    let w = layer.readout[row][h];
                    for (b, cell) in dv[h].iter_mut().enumerate() {
                        *cell += if w & (1 << b) != 0 { grad } else { -grad };
                    }
                }
            }
            for k in 0..K {
                let grad = grads[k];
                if grad == 0 {
                    continue;
                }
                let row = rows[k];
                for h in 0..HEADS {
                    layer.readout[row][h] = update(&mut ov[row][h], state.signs[h], grad);
                }
                for (j, &active) in flags[k].iter().enumerate() {
                    if active {
                        let g = &mut copy_votes[row][j];
                        *g = (*g + i32::from(grad)).clamp(-2048, 2048);
                        layer.copy[row][j] =
                            u64::MAX.checked_shr((32 - *g / 64) as u32).unwrap_or(0);
                    }
                }
            }
            for h in 0..HEADS {
                for &id in &state.sources[h][..state.len[h]] {
                    for (x, &g) in vv[id][h].iter_mut().zip(&dv[h]) {
                        *x = (i16::from(*x) + g / state.len[h] as i16).clamp(-120, 120) as i8;
                    }
                    layer.values[id][h] = signs(&vv[id][h]);
                }
            }
            hist.push(s, real);
            processed += 1;
            if processed % 500000 == 0 {
                eprintln!("lexical fit {processed}");
            }
            if processed == steps {
                break;
            }
        }
    }
    layer.save(dest, signature);
}

/// Calibrate tied binary readout multiplicities on the last 1% of training
/// symbols, disjoint from both the base fit and lexical vote updates.
pub fn calibrate(model: &Model, codes: &[u16], layer: &mut Layer, signature: u64, dest: &str) {
    let mut rng = Rng(546);
    let mut positions = Vec::new();
    let mut i = 0;
    while i < codes.len() {
        if i >= codes.len() * 99 / 100 {
            positions.push(i);
        }
        i += 1 + usize::from(usize::from(codes[i]) >= layer.shape.short);
    }
    let dict = model.context_vocab.as_ref().unwrap();
    let mut gains = [[0.15f64; 8]; 2];
    let mut rms = [[0.0001f64; 8]; 2];
    let mut logits = vec![0.; model.v];
    let mut x = vec![[0.; 8]; model.v];
    let unit = model.logit_scale() / DIVISOR;
    for step in 0..1600 {
        let idx = rng.below(positions.len() - 2 * MEMORY);
        let mut hist = History::new(&layer.shape);
        for &code in &codes[positions[idx]..positions[idx + MEMORY]] {
            hist.push(&layer.shape, code.into());
        }
        let mut grad = [[0.; 8]; 2];
        let mut ns = [0usize; 2];
        for p in positions[idx + MEMORY]..positions[idx + MEMORY + 32] {
            let id = dict.row(&codes[p - 8..p], 7);
            model.logits(model.emb.row(id), &mut logits);
            let state = layer.hidden(&hist);
            let branch = usize::from(hist.prefix.is_some());
            let g = &gains[branch];
            for (code, (z, features)) in logits.iter_mut().zip(&mut x).enumerate() {
                let row = layer.shape.row(hist.prefix, code);
                *features = layer
                    .features(&state, row, layer.flags(&hist, &state, code))
                    .map(|v| f64::from(v) * unit);
                *z += features.iter().zip(g).map(|(a, b)| a * b).sum::<f64>();
            }
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            logits.iter_mut().for_each(|v| *v = (*v - max).exp());
            let z = logits.iter().sum::<f64>();
            for (code, (&pr, features)) in logits.iter().zip(&x).enumerate() {
                let err = pr / z - f64::from(u8::from(code == usize::from(codes[p])));
                for h in 0..8 {
                    grad[branch][h] += err * features[h];
                }
            }
            ns[branch] += 1;
            hist.push(&layer.shape, codes[p].into());
        }
        for b in 0..2 {
            if ns[b] == 0 {
                continue;
            }
            for h in 0..8 {
                let grad = grad[b][h] / ns[b] as f64;
                rms[b][h] = 0.98 * rms[b][h] + 0.02 * grad * grad;
                gains[b][h] = (gains[b][h]
                    - 0.025 * grad
                        / ((1. + step as f64 / 150.).sqrt() * (rms[b][h] + 1e-8).sqrt()))
                .clamp(0., 4.);
            }
        }
    }
    eprintln!("head scales {gains:?}");
    layer.gains = gains.map(|g| {
        g.map(|x| {
            u64::MAX
                .checked_shr(64 - (x * 16.).round() as u32)
                .unwrap_or(0)
        })
    });
    layer.save(dest, signature);
}
