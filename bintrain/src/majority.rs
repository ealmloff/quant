//! Which channels of a majority vote respond to one value or selection bit?
#[derive(Clone, Copy, Default)]
pub struct Margin {
    tie: u64,
    below: u64,
}

impl Margin {
    pub fn from_planes(counts: &[u64; 8], selected: u32, tie: u64) -> Self {
        let needed = selected.div_ceil(2);
        let below = if needed == 0 {
            0
        } else {
            counts.iter().enumerate().fold(!0, |mask, (bit, &plane)| {
                mask & if (needed - 1) & (1 << bit) == 0 {
                    !plane
                } else {
                    plane
                }
            })
        };
        Self { tie, below }
    }

    pub fn value(self, bits: u64) -> u64 {
        (self.tie & bits) | (self.below & !bits)
    }

    pub fn selection(self, bits: u64, selected: bool, n: u32) -> u64 {
        if n % 2 == 0 {
            self.tie & if selected { bits } else { !bits }
        } else {
            self.below & if selected { !bits } else { bits }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn agrees_with_changing_one_vote_or_membership() {
        for n in 0..=32u32 {
            for ones in 0..=n {
                let y = ones * 2 >= n;
                let planes = std::array::from_fn(|i| 0u64.wrapping_sub(((ones >> i) & 1) as u64));
                let margin = Margin::from_planes(
                    &planes,
                    n,
                    0u64.wrapping_sub((ones == n.div_ceil(2)) as u64),
                );
                for bit in [0, 1] {
                    let word = 0u64.wrapping_sub(bit as u64);
                    assert_eq!(
                        margin.selection(word, false, n) != 0,
                        y != ((ones + bit) * 2 >= n + 1)
                    );
                    if n > 0 && ((bit == 0 && ones < n) || (bit == 1 && ones > 0)) {
                        assert_eq!(
                            margin.selection(word, true, n) != 0,
                            y != ((ones - bit) * 2 >= n - 1)
                        );
                        assert_eq!(
                            margin.value(word) != 0,
                            y != ((ones - bit + (1 - bit)) * 2 >= n)
                        );
                    }
                }
            }
        }
    }
}
