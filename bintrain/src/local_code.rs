use crate::{Rng, GC};

/// Add the gradient of the Hamming distance to a fixed binary character
/// code, using the linear layer's usual near-threshold backward window.
pub fn supervise(bits: &[u64], windows: &[u64], signal: &mut [i32], character: u16, strength: i32) {
    let mut rng = Rng(u64::from(character) * 0x100000001b3);
    for ((&actual, &window), signal) in bits.iter().zip(windows).zip(signal.chunks_exact_mut(64)) {
        let target = rng.next();
        let mut active = (target ^ actual) & window;
        while active != 0 {
            let i = active.trailing_zeros() as usize;
            let update = if actual & (1 << i) == 0 {
                -strength
            } else {
                strength
            };
            signal[i] = (signal[i] + update).clamp(-GC, GC);
            active &= active - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn votes_reduce_hamming_loss_only_inside_backward_window() {
        let actual = [0x37642, !0];
        let windows = [0x7777777777777777, u64::MAX];
        let target = 27;
        let mut codes = Rng(u64::from(target) * 0x100000001b3);
        let mut gradients = [0; 128];
        supervise(&actual, &windows, &mut gradients, target, 32);
        for (word, values) in gradients.chunks(64).enumerate() {
            let code = codes.next();
            for (i, &g) in values.iter().enumerate() {
                let bit = 1 << i;
                let before = (actual[word] ^ code).count_ones() as i32;
                let after = (actual[word] ^ code ^ bit).count_ones() as i32;
                if windows[word] & bit != 0 && before > after {
                    assert_eq!(g, if actual[word] & bit != 0 { 32 } else { -32 });
                } else {
                    assert_eq!(g, 0);
                }
            }
        }
    }
}
