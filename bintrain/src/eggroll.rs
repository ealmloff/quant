//! Forward-only ES on a binary cube. A sparse rank-one Rademacher matrix
//! specifies the difference between two admissible binary configurations.
use crate::{vloss, Grad, Model, Rng, Tape};

struct Entry {
    index: usize,
    sign: i32,
    original: i32,
}

fn factor(len: usize, stride: usize, rng: &mut Rng) -> Vec<(usize, i32)> {
    // One random entry per stratum bounds the support without allocating a permutation.
    (0..len)
        .step_by(stride)
        .map(|start| {
            let index = start + rng.below((len - start).min(stride));
            (index, if rng.next() & 1 == 0 { -1 } else { 1 })
        })
        .collect()
}

fn draw(model: &mut Model, ntens: usize, stride: usize, rng: &mut Rng) -> Vec<Vec<Entry>> {
    (0..ntens)
        .map(|id| {
            if let Some(bits) = model.bits(id) {
                assert!(bits.m.is_empty(), "EGGROLL requires binary weights");
                let cols = factor(bits.nb(), stride, rng);
                let mut entries = Vec::new();
                for (r, u) in factor(bits.rows, stride, rng) {
                    for &(c, v) in &cols {
                        let index = r * bits.nb() + c;
                        entries.push(Entry {
                            index,
                            sign: u * v,
                            original: i32::from(bits.s[index]),
                        });
                    }
                }
                entries
            } else {
                let values = model.ints(id);
                factor(values.len(), stride, rng)
                    .into_iter()
                    .map(|(index, sign)| Entry {
                        index,
                        sign,
                        original: values[index],
                    })
                    .collect()
            }
        })
        .collect()
}

fn install(model: &mut Model, direction: &[Vec<Entry>], side: i32) {
    for (id, entries) in direction.iter().enumerate() {
        if let Some(bits) = model.bits(id) {
            for e in entries {
                let target = if side == 0 { e.original } else { side * e.sign };
                if i32::from(bits.s[e.index]) != target {
                    bits.flip(e.index);
                }
            }
        } else {
            let values = model.ints(id);
            for e in entries {
                values[e.index] = e.original + side * e.sign;
            }
        }
    }
}

pub struct Search {
    pub pairs: usize,
    pub stride: usize,
    pub rng: Rng,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{embedding::Layout, Rule};

    #[test]
    fn antithetic_candidates_are_rank_one_and_restore_every_tensor() {
        let mut rng = Rng(7);
        let mut model = Model::new(64, 8, Rule::Gate, 1.5, 1, Layout::new(1, 8, 1, 1), &mut rng);
        let n = model.grad().len();
        let snapshot = |m: &mut Model| {
            (0..n)
                .map(|i| {
                    if let Some(b) = m.bits(i) {
                        (b.w.clone(), b.s.clone(), vec![])
                    } else {
                        (vec![], vec![], m.ints(i).clone())
                    }
                })
                .collect::<Vec<_>>()
        };
        let before = snapshot(&mut model);
        let d = draw(&mut model, n, 8, &mut rng);
        for side in [1, -1] {
            install(&mut model, &d, side);
            for (id, entries) in d.iter().enumerate() {
                if let Some(b) = model.bits(id) {
                    for e in entries {
                        assert_eq!(i32::from(b.s[e.index]), side * e.sign);
                        assert_eq!(crate::bit(&b.w, e.index), side * e.sign == 1);
                    }
                    let cols = b.nb().div_ceil(8);
                    for row in entries.chunks(cols) {
                        for (c, e) in row.iter().enumerate() {
                            assert_eq!(e.sign * row[0].sign, entries[c].sign * entries[0].sign);
                        }
                    }
                }
            }
        }
        install(&mut model, &d, 0);
        assert_eq!(snapshot(&mut model), before);
    }
}

impl Search {
    pub fn step(
        &mut self,
        model: &mut Model,
        tapes: &mut [Tape],
        data: &[u16],
        starts: &[usize],
        momentum: &mut Grad,
        decay: u32,
        rate: f64,
        int_rate: f64,
    ) -> (f64, usize) {
        assert!(self.stride > 0 && self.pairs > 0 && starts.len() % self.pairs == 0);
        for a in momentum.iter_mut().flatten() {
            *a -= *a >> decay;
        }
        let mut loss = 0.0;
        for contexts in starts.chunks_exact(starts.len() / self.pairs) {
            let direction = draw(model, momentum.len(), self.stride, &mut self.rng);
            install(model, &direction, 1);
            let plus = vloss(model, tapes, data, contexts);
            install(model, &direction, -1);
            let minus = vloss(model, tapes, data, contexts);
            install(model, &direction, 0);
            loss += (plus + minus) * 0.5;
            let gain = ((minus - plus) * 65536.0).round() as i32;
            for (acc, entries) in momentum.iter_mut().zip(direction) {
                for e in entries {
                    acc[e.index] = acc[e.index].saturating_add(gain * e.sign);
                }
            }
        }
        let mut flips = 0;
        for (id, acc) in momentum.iter_mut().enumerate() {
            let bits = model.bits(id);
            let fraction = if bits.is_some() { rate } else { int_rate };
            let k = (fraction * acc.len() as f64).ceil() as usize;
            let mut candidates = Vec::new();
            for (i, &m) in acc.iter().enumerate() {
                let score = bits.as_ref().map_or(m.abs(), |b| -i32::from(b.s[i]) * m);
                if score > 0 {
                    candidates.push((score, i));
                }
            }
            if candidates.len() > k {
                candidates.select_nth_unstable_by(k, |a, b| b.cmp(a));
                candidates.truncate(k);
            }
            if let Some(b) = bits {
                flips += candidates.len();
                for (_, i) in candidates {
                    b.flip(i);
                    acc[i] = 0;
                }
            } else {
                let values = model.ints(id);
                for (_, i) in candidates {
                    values[i] += acc[i].signum();
                    acc[i] = 0;
                }
            }
        }
        (loss / self.pairs as f64, flips)
    }
}
