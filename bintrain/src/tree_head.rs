//! Hierarchical vocabulary projection. Internal branch probabilities depend
//! on the final packed stream. Teacher-forced training visits one leaf path.
use crate::{bit, rsh, Grad, Model, Tape, T};
use std::fs;
pub struct Tree {
    nodes: Vec<Vec<(usize, bool)>>,
    leaves: Vec<usize>,
    pub signature: u64,
}
impl Tree {
    pub fn load(path: &str, v: usize, signature: u64) -> Self {
        assert!(v.is_power_of_two());
        let data = fs::read(path).expect("read output tree");
        assert!(data.starts_with(b"HTR1") && data.len() == 12 + 2 * v);
        assert_eq!(
            u64::from_le_bytes(data[4..12].try_into().unwrap()),
            signature
        );
        let leaves: Vec<_> = data[12..]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()) as usize)
            .collect();
        let mut nodes = vec![vec![]; v];
        for (leaf, &id) in leaves.iter().enumerate() {
            assert!(nodes[id].is_empty());
            let mut j = leaf + v;
            while j > 1 {
                let label = j % 2 == 1;
                j /= 2;
                nodes[id].push((j - 1, label));
            }
        }
        let signature = data.iter().fold(signature, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        Self {
            nodes,
            leaves,
            signature,
        }
    }
    pub fn initialize(&self, counts: &[u32], bias: &mut [i32], scale: f64) {
        let mut totals = vec![[1u32; 2]; self.leaves.len()];
        for (&n, path) in counts.iter().zip(&self.nodes) {
            for &(i, d) in path {
                totals[i][usize::from(d)] += n;
            }
        }
        for (b, [l, r]) in bias.iter_mut().zip(totals) {
            *b = ((f64::from(r) / f64::from(l)).ln() / scale).round() as i32;
        }
    }
    pub fn logits(&self, m: &Model, x: &[u64], out: &mut [f64]) {
        let v = out.len();
        let mut mass = vec![0.; 2 * v];
        let scale = m.logit_scale();
        for i in 1..v {
            let z = f64::from(m.integer_logit(x, i - 1)) * scale;
            let neg = -z.max(0.) - (-z.abs()).exp().ln_1p();
            mass[2 * i] = mass[i] + neg;
            mass[2 * i + 1] = mass[i] + neg + z;
        }
        for (i, &id) in self.leaves.iter().enumerate() {
            out[id] = mass[v + i];
        }
    }
    pub fn loss(
        &self,
        m: &Model,
        tape: &mut Tape,
        lvl: usize,
        targets: &[u16],
        mut grad: Option<&mut Grad>,
    ) -> f64 {
        let d = m.d;
        let scale = m.logit_scale();
        let mut total = 0.;
        for (p, &id) in targets.iter().take(T).enumerate() {
            let x = &tape.xs[(lvl * T + p) * m.w..(lvl * T + p + 1) * m.w];
            tape.tmp[..d].fill(0);
            for &(row, positive) in &self.nodes[usize::from(id)] {
                let z = f64::from(m.integer_logit(x, row)) * scale;
                let signed = if positive { -z } else { z };
                total += signed.max(0.) + (-signed.abs()).exp().ln_1p();
                if let Some(g) = grad.as_deref_mut() {
                    let e = ((1. / (1. + (-z).exp()) - f64::from(positive)) * 1024.).round() as i32;
                    g[2][row] += e;
                    let off = row * d;
                    for j in 0..d {
                        g[1][off + j] += if bit(x, j) { e } else { -e };
                        tape.tmp[j] += e * i32::from(m.head.s[off + j]);
                    }
                }
            }
            if grad.is_some() {
                for j in 0..d {
                    tape.g[p * d + j] += rsh(tape.tmp[j], 2);
                }
            }
        }
        total
    }
}

impl Tree {
    /// Each additional sign-product column changes an observed branch logit
    /// by +s or -s. Compute the exact difference between those two binomial
    /// losses and alternate their two binary factors. Unobserved branches
    /// receive no observations. Pseudocounts shrink rare pairs to the prior.
    pub fn fit_pairs(
        &self,
        m: &mut Model,
        tokens: &[u16],
        ends: &[usize],
        prior: f32,
        rounds: usize,
        rng: &mut crate::Rng,
    ) {
        use std::collections::BTreeMap;
        let v = m.v;
        let mut counts = vec![BTreeMap::<usize, [u32; 2]>::new(); v];
        let mut start = 0;
        for &end in ends {
            for pair in tokens[start..end].windows(2) {
                let row = &mut counts[usize::from(pair[0])];
                for &(node, direction) in &self.nodes[usize::from(pair[1])] {
                    row.entry(node).or_default()[usize::from(direction)] += 1;
                }
            }
            start = end;
        }
        let scale = m.logit_scale() as f32;
        let base: Vec<_> = m.hb.iter().map(|b| *b as f32 * scale).collect();
        let mut offsets = vec![0];
        let mut ids = vec![];
        let mut yes = vec![];
        let mut all = vec![];
        let mut z = vec![];
        for row in counts {
            for (j, [l, r]) in row {
                let p = 1. / (1. + (-base[j]).exp());
                ids.push(j);
                yes.push(r as f32 + prior * p);
                all.push((l + r) as f32 + prior);
                z.push(base[j]);
            }
            offsets.push(ids.len());
        }
        let (mut input, mut output, mut votes) = (vec![1i32; v], vec![1i32; v], vec![0i64; v]);
        let mut scores = vec![0i32; ids.len()];
        for b in 0..m.d {
            for i in 0..scores.len() {
                scores[i] = ((yes[i] - all[i] / (1. + (-z[i]).exp())) * 1024.).round() as i32;
            }
            for y in &mut output {
                *y = if rng.next() & 1 == 0 { 1 } else { -1 };
            }
            for _ in 0..rounds {
                votes.fill(0);
                for row in 0..v {
                    let ix = offsets[row]..offsets[row + 1];
                    let s: i64 = ix
                        .clone()
                        .map(|i| i64::from(scores[i]) * i64::from(output[ids[i]]))
                        .sum();
                    input[row] = if s >= 0 { 1 } else { -1 };
                    for i in ix {
                        votes[ids[i]] += i64::from(input[row]) * i64::from(scores[i]);
                    }
                }
                for (y, vote) in output.iter_mut().zip(&votes) {
                    *y = if *vote >= 0 { 1 } else { -1 };
                }
            }
            for row in 0..v {
                let i = row * m.d + b;
                if i32::from(m.head.s[i]) != output[row] {
                    m.head.flip(i);
                }
                if i32::from(m.emb.s[i]) != input[row] {
                    m.emb.flip(i);
                }
                for ix in offsets[row]..offsets[row + 1] {
                    z[ix] += scale * (input[row] * output[ids[ix]]) as f32;
                }
            }
        }
    }
}
