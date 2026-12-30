//! Exact evaluation of a dense binary residual gate. The value projection
//! only contributes on lanes selected by its gate at this input.
use crate::{hd64, packed, Lin};

pub fn apply(lin: &Lin, input: &[u64], forced: u64, out: &mut [u64]) {
    let (values, gates) = out.split_at_mut(out.len() / 2);
    let width = values.len() * 64;
    let words = lin.b.wi;
    let bits = lin.b.nb() as i32;
    for (word, (value, gate)) in values.iter_mut().zip(gates).enumerate() {
        let row = word * 64;
        let gate_row = width + row;
        let mut distances = [0; 64];
        unsafe { hd64(input, &lin.b.w[gate_row * words..], words, &mut distances) }
        let open =
            packed::thresholds(&distances, &lin.th[gate_row..gate_row + 64], bits, 0).0 | forced;
        *gate = open;
        let mut selected = open;
        *value = 0;
        while selected != 0 {
            let lane = selected.trailing_zeros() as usize;
            let i = row + lane;
            let distance: u32 = lin
                .b
                .row(i)
                .iter()
                .zip(input)
                .map(|(w, x)| (w ^ x).count_ones())
                .sum();
            if bits - 2 * distance as i32 + lin.th[i] >= 0 {
                *value |= 1 << lane;
            }
            selected &= selected - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_open_value_lanes_affect_residual() {
        let mut rng = crate::Rng(44);
        let lin = Lin::new(4, 256, 2., &mut rng);
        let x = [rng.next(), rng.next(), rng.next(), rng.next()];
        let mut full = [0; 4];
        lin.apply(&x, &mut full, &mut [0; 4]);
        for forced in [0, 0x3f, !0] {
            let mut sparse = [0; 4];
            apply(&lin, &x, forced, &mut sparse);
            for i in 0..2 {
                let gate = full[i + 2] | forced;
                assert_eq!(sparse[i + 2], gate);
                assert_eq!(sparse[i] & gate, full[i] & gate);
            }
        }
    }
}
