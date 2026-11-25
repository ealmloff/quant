//! Local Boolean differences through a binary linear layer and residual gate.
use crate::{bit, Lin, Rule, GC};

impl Lin {
    /// Signal for independently flipping each input bit through the whole gate.
    /// The downstream integer signal is held fixed during these local differences.
    pub fn back_gate(
        &self,
        input: &[u64],
        residual: &[u64],
        raw: &[u64],
        signal: &[i32],
        rule: Rule,
        scale: i32,
        output: &mut [i32],
    ) {
        let columns = self.b.nb();
        let rows = residual.len() * 64;
        assert_eq!(columns, self.xin * 64);
        assert!(self.b.m.is_empty());
        let output = &mut output[..columns];
        output.fill(0);
        for row in 0..rows {
            if signal[row] == 0 {
                continue;
            }
            let mut pre = [0i32; 2];
            for (branch, value) in pre[..rule.k()].iter_mut().enumerate() {
                let index = branch * rows + row;
                let distance: u32 = self
                    .b
                    .row(index)
                    .iter()
                    .zip(input)
                    .map(|(&weight, &x)| (weight ^ x).count_ones())
                    .sum();
                *value = columns as i32 - 2 * distance as i32 + self.th[index];
            }
            let s = 0u64.wrapping_sub(bit(residual, row) as u64);
            let a = 0u64.wrapping_sub(bit(raw, row) as u64);
            let b = if rule.k() == 2 {
                0u64.wrapping_sub(bit(raw, rows + row) as u64)
            } else {
                0
            };
            let before = rule.apply(s, a, b);
            let oriented = if before == 0 {
                -signal[row]
            } else {
                signal[row]
            };
            for (word, &x) in input.iter().enumerate() {
                let mut crossing = [0u64; 2];
                for (branch, changed) in crossing[..rule.k()].iter_mut().enumerate() {
                    let mismatch = self.b.row(branch * rows + row)[word] ^ x;
                    *changed = match pre[branch] {
                        0 | 1 => !mismatch,
                        -2 | -1 => mismatch,
                        _ => 0,
                    };
                }
                let mut changed = before ^ rule.apply(s, a ^ crossing[0], b ^ crossing[1]);
                while changed != 0 {
                    let lane = changed.trailing_zeros() as usize;
                    let update = if x & (1 << lane) == 0 {
                        -oriented
                    } else {
                        oriented
                    };
                    output[word * 64 + lane] += update;
                    changed &= changed - 1;
                }
            }
        }
        for value in output.iter_mut() {
            let scaled = i64::from(*value) * i64::from(scale);
            let rounded = if self.sh == 0 {
                scaled
            } else {
                (scaled + (1 << (self.sh - 1))) >> self.sh
            };
            *value = rounded.clamp(-i64::from(GC), i64::from(GC)) as i32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_signal_matches_individual_forward_bit_flips() {
        let mut rng = crate::Rng(91);
        for rule in [
            Rule::Gate,
            Rule::Tog,
            Rule::Latch,
            Rule::Maj,
            Rule::Xor,
            Rule::Over,
        ] {
            // Construct a dense layer directly so tests do not depend on global options.
            let mut linear = Lin {
                b: crate::BitT::new(64 * rule.k(), 2, &mut rng),
                th: vec![0; 64 * rule.k()],
                wnd: 8,
                sh: 3,
                xin: 2,
            };
            let input = [rng.next(), rng.next()];
            let residual = [rng.next()];
            for row in 0..linear.b.rows {
                let distance: u32 = linear
                    .b
                    .row(row)
                    .iter()
                    .zip(input)
                    .map(|(&weight, x)| (weight ^ x).count_ones())
                    .sum();
                // Include every crossing boundary and inactive rows.
                linear.th[row] = 2 * distance as i32 - 128 + (row % 9) as i32 - 4;
            }
            let mut raw = [0u64; 2];
            let mut windows = [0u64; 2];
            linear.apply(&input, &mut raw[..rule.k()], &mut windows[..rule.k()]);
            let b = if rule.k() == 2 { raw[1] } else { 0 };
            let before = rule.apply(residual[0], raw[0], b);
            let signal: Vec<i32> = (0..64).map(|_| (rng.next() % 129) as i32 - 64).collect();
            let mut actual = vec![0; 128];
            linear.back_gate(&input, &residual, &raw, &signal, rule, 4, &mut actual);
            for column in 0..128 {
                let mut flipped = input;
                flipped[column / 64] ^= 1 << (column % 64);
                let mut after = [0u64; 2];
                linear.apply(&flipped, &mut after[..rule.k()], &mut windows[..rule.k()]);
                let b = if rule.k() == 2 { after[1] } else { 0 };
                let changed = before ^ rule.apply(residual[0], after[0], b);
                let mut expected = 0;
                for row in 0..64 {
                    if changed & (1 << row) != 0 {
                        expected += if bit(&input, column) == (before & (1 << row) != 0) {
                            signal[row]
                        } else {
                            -signal[row]
                        };
                    }
                }
                assert_eq!(
                    actual[column],
                    crate::rsh(expected * 4, linear.sh).clamp(-GC, GC)
                );
            }
        }
    }
}
