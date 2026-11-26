//! Exact inference for a Boolean residual gate whose value rows are constant
//! wherever the gate can open. Closed lanes need no value or gate dot product.
use crate::Lin;

struct Test {
    weight: u64,
    radius: u32,
    lane: u64,
}
struct Word {
    input: usize,
    always_open: u64,
    tests: Vec<Test>,
}
pub struct Gates {
    values: Vec<u64>,
    words: Vec<Word>,
}
impl Gates {
    pub fn compile(lin: &Lin, width: usize) -> Option<Self> {
        if lin.b.wi != 1 || !lin.b.m.is_empty() || lin.b.rows != 2 * width {
            return None;
        }
        let mut values = vec![0; width / 64];
        let mut words = Vec::with_capacity(values.len());
        for (word, value_bits) in values.iter_mut().enumerate() {
            let base = width + 64 * word;
            let mut output = Word {
                input: (base / 64) % lin.xin,
                always_open: 0,
                tests: vec![],
            };
            for i in 0..64 {
                let gate = lin.th[base + i];
                if gate < -64 {
                    continue;
                }
                let value = lin.th[word * 64 + i];
                let lane = 1 << i;
                if value >= 64 {
                    *value_bits |= lane;
                } else if value >= -64 {
                    return None;
                }
                if gate >= 64 {
                    output.always_open |= lane;
                } else {
                    output.tests.push(Test {
                        weight: lin.b.w[base + i],
                        radius: ((64 + gate) / 2) as u32,
                        lane,
                    });
                }
            }
            words.push(output);
        }
        Some(Self { values, words })
    }
    pub fn apply(&self, input: &[u64], output: &mut [u64]) {
        let (values, gates) = output.split_at_mut(self.words.len());
        values.copy_from_slice(&self.values);
        for (gate, word) in gates.iter_mut().zip(&self.words) {
            let x = input[word.input];
            *gate = word.tests.iter().fold(word.always_open, |bits, test| {
                let open = (test.weight ^ x).count_ones() <= test.radius;
                bits | (0u64.wrapping_sub(u64::from(open)) & test.lane)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BitT, Rng, Rule};

    #[test]
    fn preserves_residuals_at_extreme_thresholds_and_ties() {
        let mut rng = Rng(7832);
        let d = 128;
        let mut lin = Lin {
            b: BitT::new(2 * d, 1, &mut rng),
            th: vec![0; 2 * d],
            wnd: 6,
            sh: 0,
            xin: 3,
        };
        for i in 0..d {
            lin.th[i + d] = [-65, -64, 0, 1, 63, 64][i % 6];
            lin.th[i] = if i % 6 == 0 {
                0
            } else if i % 2 == 1 {
                -65
            } else {
                64
            };
        }
        let gates = Gates::compile(&lin, d).unwrap();
        for _ in 0..100 {
            let input = [rng.next(), rng.next(), rng.next()];
            let (mut dense, mut fast) = ([0; 4], [0; 4]);
            lin.apply(&input, &mut dense, &mut [0; 4]);
            gates.apply(&input, &mut fast);
            for i in 0..2 {
                let prev = rng.next();
                assert_eq!(
                    Rule::Gate.apply(prev, dense[i], dense[2 + i]),
                    Rule::Gate.apply(prev, fast[i], fast[2 + i])
                );
            }
        }
        lin.th[1] = -64;
        assert!(Gates::compile(&lin, d).is_none());
    }
}
