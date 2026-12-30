//! Exact signed integer times binary matrix products using bit planes.
//! A sign column packs 64 reduction terms into each word. Integer coefficients
//! use two’s-complement planes, including the negative sign-plane coefficient.

use fearless_simd::{prelude::*, u64x4};

/// Transpose a 64 by 64 bit tile, with the low bit representing column zero.
fn transpose(tile: &mut [u64; 64]) {
    let masks = [
        0x5555_5555_5555_5555,
        0x3333_3333_3333_3333,
        0x0f0f_0f0f_0f0f_0f0f,
        0x00ff_00ff_00ff_00ff,
        0x0000_ffff_0000_ffff,
        0x0000_0000_ffff_ffff,
    ];
    for (stage, mask) in masks.into_iter().enumerate() {
        let shift = 1 << stage;
        for base in (0..64).step_by(2 * shift) {
            for row in base..base + shift {
                let swap = ((tile[row] >> shift) ^ tile[row + shift]) & mask;
                tile[row] ^= swap << shift;
                tile[row + shift] ^= swap;
            }
        }
    }
}

pub fn pack_sign_columns(signs: &[&[i8]], columns: usize) -> Vec<u64> {
    let words = signs.len().div_ceil(64);
    let mut packed = vec![0; columns * words];
    for column0 in (0..columns).step_by(64) {
        let count = (columns - column0).min(64);
        for (word, rows) in signs.chunks(64).enumerate() {
            let mut tile = [0; 64];
            for (row, values) in rows.iter().enumerate() {
                for bit in 0..count {
                    tile[row] |= ((values[column0 + bit] > 0) as u64) << bit;
                }
            }
            transpose(&mut tile);
            for column in 0..count {
                packed[(column0 + column) * words + word] = tile[column];
            }
        }
    }
    packed
}

/// One vector of signed coefficients. Planes are contiguous across reduction words.
pub struct Planes {
    data: Vec<u64>,
    words: usize,
    bits: usize,
    sum: i32,
}

impl Planes {
    pub fn new(values: impl Iterator<Item = i16>, len: usize) -> Self {
        let values: Vec<i16> = values.collect();
        assert_eq!(values.len(), len);
        let words = len.div_ceil(64);
        let magnitude = values
            .iter()
            .fold(0u16, |mask, &value| mask | ((value ^ (value >> 15)) as u16));
        let bits = (17 - magnitude.leading_zeros()) as usize;
        let mut data = vec![0; bits * words];
        for (word, chunk) in values.chunks(64).enumerate() {
            let mut tile = [0; 64];
            for (row, &value) in chunk.iter().enumerate() {
                tile[row] = value as u16 as u64;
            }
            transpose(&mut tile);
            for bit in 0..bits {
                data[bit * words + word] = tile[bit];
            }
        }
        let sum = values
            .iter()
            .fold(0i32, |sum, &value| sum.wrapping_add(value as i32));
        Self {
            data,
            words,
            bits,
            sum,
        }
    }

    pub fn sum(&self) -> i32 {
        self.sum
    }

    /// sum(coefficients[i] * signs[i]), with 1 for a set sign bit and -1 otherwise.
    #[cfg(test)]
    pub fn dot(&self, signs: &[u64]) -> i32 {
        fearless_simd::dispatch!(fearless_simd::Level::new(), simd => self.dot_simd(simd, signs))
    }

    #[inline(always)]
    pub fn dot_simd<S: Simd>(&self, simd: S, signs: &[u64]) -> i32 {
        assert_eq!(signs.len(), self.words);
        let mut selected = 0i32;
        for bit in 0..self.bits {
            let plane = &self.data[bit * self.words..(bit + 1) * self.words];
            let mut totals = u64x4::splat(simd, 0);
            let end = self.words / 4 * 4;
            for i in (0..end).step_by(4) {
                let a = u64x4::from_slice(simd, &plane[i..i + 4]);
                let b = u64x4::from_slice(simd, &signs[i..i + 4]);
                totals += (a & b).count_ones();
            }
            let tail: u32 = plane[end..]
                .iter()
                .zip(&signs[end..])
                .map(|(&a, &b)| (a & b).count_ones())
                .sum();
            let count = totals.iter().sum::<u64>() as i32 + tail as i32;
            let weighted = count.wrapping_shl(bit as u32);
            if bit + 1 == self.bits {
                selected = selected.wrapping_sub(weighted);
            } else {
                selected = selected.wrapping_add(weighted);
            }
        }
        selected.wrapping_mul(2).wrapping_sub(self.sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_preserves_bit_coordinates() {
        for row in 0..64 {
            for column in 0..64 {
                let mut tile = [0; 64];
                tile[row] = 1 << column;
                transpose(&mut tile);
                assert_eq!(tile[column], 1 << row);
                assert_eq!(tile.iter().map(|word| word.count_ones()).sum::<u32>(), 1);
            }
        }
    }

    #[test]
    fn signed_dot_matches_scalar_including_tails_and_extremes() {
        let mut rng = crate::Rng(123);
        for len in [0, 1, 31, 32, 63, 64, 65, 128, 257, 4096] {
            let signs: Vec<Vec<i8>> = (0..len)
                .map(|_| {
                    (0..67)
                        .map(|_| if rng.next() & 1 == 1 { 1 } else { -1 })
                        .collect()
                })
                .collect();
            let refs: Vec<&[i8]> = signs.iter().map(Vec::as_slice).collect();
            let packed = pack_sign_columns(&refs, 67);
            for mode in 0..5 {
                let values: Vec<i16> = (0..len)
                    .map(|_| match mode {
                        0 => 0,
                        1 => -1,
                        2 => i16::MIN,
                        3 => i16::MAX,
                        _ => rng.next() as i16,
                    })
                    .collect();
                let planes = Planes::new(values.iter().copied(), len);
                for column in 0..67 {
                    let expected = values.iter().zip(&signs).fold(0i32, |sum, (&z, x)| {
                        sum.wrapping_add(z as i32 * x[column] as i32)
                    });
                    let words = len.div_ceil(64);
                    assert_eq!(
                        planes.dot(&packed[column * words..(column + 1) * words]),
                        expected
                    );
                }
            }
        }
    }
}
