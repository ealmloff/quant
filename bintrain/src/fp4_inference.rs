//! CPU inference for the pre-norm E2M1 sum transformer in train.py. Decode
//! weights once, then use the identical causal byte decoder as the binary LM.
use crate::T;
use std::{
    fs::File,
    io::{BufReader, Read},
};

struct Reader(BufReader<File>);

impl Reader {
    fn floats(&mut self, n: usize) -> Vec<f32> {
        let mut buf = vec![0; n * 4];
        self.0.read_exact(&mut buf).unwrap();
        buf.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    fn matrix(&mut self, rows: usize, cols: usize) -> Vec<f32> {
        let n = rows * cols;
        let blocks = n.div_ceil(32);
        let mut bytes = vec![0; blocks * 16];
        self.0.read_exact(&mut bytes).unwrap();
        let mut scales = vec![0; 2 * blocks];
        self.0.read_exact(&mut scales).unwrap();
        const LEVELS: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        (0..n)
            .map(|i| {
                let code = (bytes[i / 2] >> ((i % 2) * 4)) & 15;
                let b = i / 32 * 2;
                let h = u16::from_le_bytes([scales[b], scales[b + 1]]);
                let e = h >> 10;
                let frac = f32::from(h & 1023);
                assert!(e < 31, "invalid E2M1 scale");
                let scale = if e == 0 {
                    frac * 2f32.powi(-24)
                } else {
                    (1. + frac / 1024.) * 2f32.powi(i32::from(e) - 15)
                };
                let x = scale * LEVELS[usize::from(code & 7)];
                if code < 8 {
                    x
                } else {
                    -x
                }
            })
            .collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for k in 0..8 {
            lanes[k] = x[k].mul_add(y[k], lanes[k]);
        }
    }
    lanes.iter().sum::<f32>()
        + a.chunks_exact(8)
            .remainder()
            .iter()
            .zip(b.chunks_exact(8).remainder())
            .map(|(x, y)| x * y)
            .sum::<f32>()
}

struct Linear {
    weights: Vec<f32>,
    bias: Vec<f32>,
}
impl Linear {
    fn load(reader: &mut Reader, inputs: usize, outputs: usize) -> Self {
        let weights = reader.matrix(outputs, inputs);
        reader.floats(outputs); // gains are unused for floating activations
        Self {
            weights,
            bias: reader.floats(outputs),
        }
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.weights
            .chunks_exact(x.len())
            .zip(&self.bias)
            .map(|(w, b)| dot(w, x) + b)
            .collect()
    }
}
fn norm(x: &[f32]) -> Vec<f32> {
    let inv = 1. / (dot(x, x) / x.len() as f32 + 1e-6).sqrt();
    x.iter().map(|v| v * inv).collect()
}

#[link(name = "m")]
extern "C" {
    fn erff(x: f32) -> f32;
}

struct Block {
    qkv: Linear,
    ao: Linear,
    m1: Linear,
    m2: Linear,
    relative: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl Block {
    fn step(&mut self, x: &mut [f32], p: usize, heads: usize) {
        let d = x.len();
        let dh = d / heads;
        let qkv = self.qkv.apply(&norm(x));
        self.keys[p * d..(p + 1) * d].copy_from_slice(&qkv[d..2 * d]);
        self.values[p * d..(p + 1) * d].copy_from_slice(&qkv[2 * d..]);
        let mut context = vec![0.; d];
        for h in 0..heads {
            let off = h * dh;
            let mut scores = [0.; T];
            for (j, s) in scores[..=p].iter_mut().enumerate() {
                *s = dot(
                    &qkv[off..off + dh],
                    &self.keys[j * d + off..j * d + off + dh],
                ) / (dh as f32).sqrt()
                    + self.relative[h * T + p - j];
            }
            let scores = &mut scores[..=p];
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
            }
            let z = scores.iter().sum::<f32>();
            for (j, s) in scores.iter().enumerate() {
                for k in 0..dh {
                    context[off + k] += s / z * self.values[j * d + off + k];
                }
            }
        }
        for (a, b) in x.iter_mut().zip(self.ao.apply(&context)) {
            *a += b;
        }
        let mut hidden = self.m1.apply(&norm(x));
        for a in &mut hidden {
            *a = 0.5 * *a * (1. + unsafe { erff(*a * std::f32::consts::FRAC_1_SQRT_2) });
        }
        for (a, b) in x.iter_mut().zip(self.m2.apply(&hidden)) {
            *a += b;
        }
    }
}

pub struct Transformer {
    d: usize,
    heads: usize,
    emb: Vec<f32>,
    head: Vec<f32>,
    bias: Vec<f32>,
    scale: f32,
    blocks: Vec<Block>,
    last: Vec<u16>,
    output: Vec<f32>,
}
impl Transformer {
    pub fn load(
        path: &str,
        signature: u64,
        v: usize,
        d: usize,
        layers: usize,
        heads: usize,
    ) -> Self {
        Self::load_vocab(path, signature, v, d, layers, heads, None)
    }
    pub fn load_vocab(
        path: &str,
        signature: u64,
        v: usize,
        d: usize,
        layers: usize,
        heads: usize,
        inputs: Option<usize>,
    ) -> Self {
        assert!(heads > 0 && d % heads == 0);
        let mut r = Reader(BufReader::new(File::open(path).unwrap()));
        let mut header = [0; 4];
        r.0.read_exact(&mut header).unwrap();
        assert_eq!(&header, if inputs.is_some() { b"E2C1" } else { b"E2P1" });
        let mut stored = [0; 8];
        r.0.read_exact(&mut stored).unwrap();
        assert_eq!(
            u64::from_le_bytes(stored),
            signature,
            "tokenizer signature mismatch"
        );
        for dimension in [v, d, layers, heads].into_iter().chain(inputs) {
            let mut field = [0; 4];
            r.0.read_exact(&mut field).unwrap();
            assert_eq!(
                u32::from_le_bytes(field) as usize,
                dimension,
                "E2M1 architecture mismatch"
            );
        }
        let emb = r.matrix(inputs.unwrap_or(v + 1), d);
        let head = r.matrix(v, d);
        let scale = r.floats(1)[0];
        let bias = r.floats(v);
        let blocks = (0..layers)
            .map(|_| {
                let relative = r.floats(heads * T);
                r.floats(heads); // binary attention thresholds
                Block {
                    relative,
                    qkv: Linear::load(&mut r, d, 3 * d),
                    ao: Linear::load(&mut r, d, d),
                    m1: Linear::load(&mut r, d, 4 * d),
                    m2: Linear::load(&mut r, 4 * d, d),
                    keys: vec![0.; T * d],
                    values: vec![0.; T * d],
                }
            })
            .collect();
        assert_eq!(
            r.0.read(&mut [0u8]).unwrap(),
            0,
            "unexpected E2M1 checkpoint size"
        );
        Self {
            d,
            heads,
            emb,
            head,
            bias,
            scale,
            blocks,
            last: vec![],
            output: vec![0.; T * d],
        }
    }
    pub fn distribution(&mut self, ctx: &[u16], probs: &mut [f64]) {
        let start = self
            .last
            .iter()
            .zip(ctx)
            .take_while(|(a, b)| a == b)
            .count();
        let d = self.d;
        for (p, &id) in ctx.iter().enumerate().skip(start) {
            let x = &mut self.output[p * d..(p + 1) * d];
            let off = usize::from(id) * d;
            x.copy_from_slice(&self.emb[off..off + d]);
            for block in &mut self.blocks {
                block.step(x, p, self.heads);
            }
        }
        self.last.clear();
        self.last.extend_from_slice(ctx);
        let x = norm(&self.output[(ctx.len() - 1) * d..ctx.len() * d]);
        for ((p, w), b) in probs
            .iter_mut()
            .zip(self.head.chunks_exact(d))
            .zip(&self.bias)
        {
            *p = f64::from(dot(w, &x) * self.scale + b);
        }
        let max = probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for p in probs.iter_mut() {
            *p = (*p - max).exp();
        }
        let inv = 1. / probs.iter().sum::<f64>();
        for p in probs {
            *p *= inv;
        }
    }
}
