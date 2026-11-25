use crate::{sign_acc8x4, BitT, A16, FAST, RECS, VOTE_KERNEL, ZQ};
use std::sync::atomic::Ordering::Relaxed;

pub fn packed_votes() -> bool {
    FAST.load(Relaxed) != 0 && ZQ.load(Relaxed) == 0 && VOTE_KERNEL.load(Relaxed) == 3
}

impl BitT {
    /// Record the vocabulary votes for the batch kernel. The backward signal
    /// is still needed immediately to train the readout and residual blocks.
    pub fn head_back(&self, input: &[u64], errors: &[i16], output: &mut [i32]) {
        RECS.with(|records| {
            let mut records = records.borrow_mut();
            let rec = records.entry(self as *const BitT as usize).or_default();
            rec.packed_x.extend_from_slice(input);
            rec.z.extend_from_slice(errors);
        });
        // The softmax and target each contribute 1024 in absolute value.
        // Rounding adds at most half the vocabulary size (at most 256).
        A16.with(|scratch| {
            let mut acc = scratch.borrow_mut();
            acc.clear();
            acc.resize(output.len(), 0);
            let bits = self.nb();
            for (group, coefficients) in errors.chunks(4).enumerate() {
                let mut z = [0; 4];
                z[..coefficients.len()].copy_from_slice(coefficients);
                if z == [0; 4] {
                    continue;
                }
                let rows = std::array::from_fn(|i| {
                    let r = (4 * group + i).min(self.rows - 1);
                    &self.s[r * bits..(r + 1) * bits]
                });
                unsafe { sign_acc8x4(&mut acc, rows, z) };
            }
            for (out, &a) in output.iter_mut().zip(acc.iter()) {
                *out = i32::from(a);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{take_recs, Rng};

    #[test]
    fn packed_head_matches_direct_signal_and_records_every_vote() {
        let mut rng = Rng(12);
        for rows in [1, 4, 65, 256] {
            let head = BitT::new(rows, 4, &mut rng);
            let input = [rng.next(), 0, u64::MAX, rng.next()];
            let mut errors = vec![0i16; rows];
            errors[0] = -1024;
            errors[rows - 1] = 512;
            for c in (4..rows.saturating_sub(1)).step_by(3) {
                errors[c] = 5;
            }
            let mut signal = vec![0; head.nb()];
            head.head_back(&input, &errors, &mut signal);
            for (i, actual) in signal.iter().enumerate() {
                let expected: i32 = errors
                    .iter()
                    .enumerate()
                    .map(|(r, &e)| i32::from(e) * i32::from(head.s[r * head.nb() + i]))
                    .sum();
                assert_eq!(*actual, expected);
            }
            let records = take_recs();
            let rec = &records[&(&head as *const BitT as usize)];
            assert_eq!(rec.packed_x, input);
            assert_eq!(rec.z, errors);
        }
    }
}
