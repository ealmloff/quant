//! Bounded memoization of one frozen binary projection. Full key equality
//! is required on every hit, including collisions in the slot index.
use crate::Lin;

pub struct Cache {
    entries: Vec<Option<Box<[u64]>>>,
    pub hits: usize,
    pub calls: usize,
}

impl Cache {
    pub fn new(slots: usize) -> Self {
        assert!(slots.is_power_of_two());
        Self {
            entries: vec![None; slots],
            hits: 0,
            calls: 0,
        }
    }

    pub fn apply(&mut self, lin: &Lin, inputs: &[u64], outputs: &mut [u64], wins: &mut [u64]) {
        let width = lin.xin;
        let out_width = lin.b.rows / 64;
        for ((key, out), win) in inputs
            .chunks_exact(width)
            .zip(outputs.chunks_exact_mut(out_width))
            .zip(wins.chunks_exact_mut(out_width))
        {
            let hash = key.iter().fold(0x517cc1b727220a95u64, |h, word| {
                (h.rotate_left(5) ^ word).wrapping_mul(0x9e3779b185ebca87)
            });
            let i = hash as usize & (self.entries.len() - 1);
            self.calls += 1;
            let slot = &mut self.entries[i];
            if let Some(entry) = slot.as_ref().filter(|e| e[..width] == *key) {
                out.copy_from_slice(&entry[width..width + out_width]);
                win.copy_from_slice(&entry[width + out_width..]);
                self.hits += 1;
            } else {
                lin.apply(key, out, win);
                let entry =
                    slot.get_or_insert_with(|| vec![0; width + 2 * out_width].into_boxed_slice());
                entry[..width].copy_from_slice(key);
                entry[width..width + out_width].copy_from_slice(out);
                entry[width + out_width..].copy_from_slice(win);
            }
        }
    }

    pub fn bytes(&self) -> usize {
        self.entries.len() * std::mem::size_of::<Option<Box<[u64]>>>()
            + self
                .entries
                .iter()
                .flatten()
                .map(|e| e.len() * 8)
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BitT, Rng};
    #[test]
    fn collisions_and_repeats_match_both_projection_outputs() {
        let mut rng = Rng(8732);
        let width = 8;
        let l = Lin {
            b: BitT::new(128, width, &mut rng),
            th: (0..128).map(|x| x - 60).collect(),
            wnd: 8,
            sh: 0,
            xin: width,
        };
        let keys: Vec<Vec<_>> = (0..3)
            .map(|_| (0..width).map(|_| rng.next()).collect())
            .collect();
        let ids = [0, 0, 1, 2, 0, 1, 1];
        let xs: Vec<_> = ids
            .iter()
            .flat_map(|&id| keys[id].iter().copied())
            .collect();
        let mut cache = Cache::new(1);
        let (mut out, mut near) = (vec![0; 14], vec![0; 14]);
        cache.apply(&l, &xs, &mut out, &mut near);
        let (mut expected, mut win) = (vec![0; 14], vec![0; 14]);
        l.apply_window(&xs, &mut expected, &mut win);
        assert_eq!((out, near), (expected, win));
        assert_eq!((cache.hits, cache.calls), (2, 7));
    }
}
