//! Four binary signs select one of sixteen exact signed coefficient sums.
use fearless_simd::{dispatch, i16x16, i16x8, i32x4, prelude::*, u8x32, Level};

pub struct Inputs {
    patterns: Vec<u8>,
    columns: usize,
}

impl Inputs {
    pub fn new(xs: &[&[u64]], columns: usize) -> Self {
        assert_eq!(columns % 64, 0);
        // Each byte expands to eight separate low bits, one per output byte.
        const SPREAD: [u64; 256] = {
            let mut table = [0; 256];
            let mut byte = 0;
            while byte < 256 {
                let mut bit = 0;
                while bit < 8 {
                    table[byte] |= (((byte >> bit) & 1) as u64) << (bit * 8);
                    bit += 1;
                }
                byte += 1;
            }
            table
        };
        let mut patterns = vec![0; xs.len().div_ceil(4) * columns];
        for (terms, output) in xs.chunks(4).zip(patterns.chunks_exact_mut(columns)) {
            for (word, lanes) in output.chunks_exact_mut(64).enumerate() {
                let mut words = [0; 4];
                for (value, input) in words.iter_mut().zip(terms) {
                    *value = input[word];
                }
                for chunk in lanes.chunks_exact_mut(8) {
                    let mut bytes = 0;
                    for (bit, value) in words.iter_mut().enumerate() {
                        bytes |= SPREAD[(*value & 255) as usize] << bit;
                        *value >>= 8;
                    }
                    chunk.copy_from_slice(&bytes.to_le_bytes());
                }
            }
        }
        Self { patterns, columns }
    }

    pub fn accumulate(
        &self,
        zs: &[&[i16]],
        row0: usize,
        votes: &mut [i32],
        decay: u32,
    ) -> Vec<i32> {
        dispatch!(Level::new(), simd => self.accumulate_simd(simd, zs, row0, votes, decay))
    }

    #[inline(always)]
    fn accumulate_simd<S: Simd>(
        &self,
        simd: S,
        zs: &[&[i16]],
        row0: usize,
        votes: &mut [i32],
        decay: u32,
    ) -> Vec<i32> {
        let mut thresholds = Vec::with_capacity(votes.len() / self.columns);
        let mut small = vec![0i16; self.columns];
        let signs: [i16x16<S>; 4] = std::array::from_fn(|bit| {
            std::array::from_fn::<_, 16, _>(
                |lane| if lane & (1 << bit) == 0 { -1i16 } else { 1i16 },
            )
            .simd_into(simd)
        });
        let terms = zs.len().next_multiple_of(4);
        let mut transposed = vec![0; 16 * terms];
        for (tile, votes) in votes.chunks_mut(16 * self.columns).enumerate() {
            let rows = votes.len() / self.columns;
            for (term, z) in zs.iter().enumerate() {
                for r in 0..rows {
                    transposed[r * terms + term] = z[row0 + tile * 16 + r];
                }
            }
            for (row, output) in votes.chunks_exact_mut(self.columns).enumerate() {
                for value in output.iter_mut() {
                    *value -= *value >> decay;
                }
                let mut budget = 0i32;
                let mut threshold = 0i32;
                for (coefficients, patterns) in transposed[row * terms..(row + 1) * terms]
                    .chunks_exact(4)
                    .zip(self.patterns.chunks_exact(self.columns))
                {
                    let magnitude: i32 = coefficients.iter().map(|&z| (z as i32).abs()).sum();
                    threshold = coefficients
                        .iter()
                        .fold(threshold, |sum, &z| sum.wrapping_add(z as i32));
                    if magnitude == 0 {
                        continue;
                    }
                    if magnitude > i16::MAX as i32 {
                        for (value, &pattern) in output.iter_mut().zip(patterns) {
                            for (bit, &z) in coefficients.iter().enumerate() {
                                let update = if pattern & (1 << bit) == 0 {
                                    -(z as i32)
                                } else {
                                    z as i32
                                };
                                *value = value.wrapping_add(update);
                            }
                        }
                        continue;
                    }
                    if budget + magnitude > i16::MAX as i32 {
                        flush(simd, &mut small, output);
                        budget = 0;
                    }
                    budget += magnitude;
                    let mut table = i16x16::splat(simd, 0);
                    for bit in 0..4 {
                        table += signs[bit] * coefficients[bit];
                    }
                    let bytes: u8x32<S> = table.bitcast();
                    let (first, second) = bytes.split();
                    let (low, high) = first.deinterleave(second);
                    let (low, high) = (low.combine(low), high.combine(high));
                    for (patterns, values) in
                        patterns.chunks_exact(32).zip(small.chunks_exact_mut(32))
                    {
                        let indices = u8x32::from_slice(simd, patterns);
                        let (a, b) = low
                            .swizzle_dyn_within_blocks(indices)
                            .interleave(high.swizzle_dyn_within_blocks(indices));
                        let a: i16x16<S> = a.bitcast();
                        let b: i16x16<S> = b.bitcast();
                        (i16x16::from_slice(simd, &values[..16]) + a)
                            .store_slice(&mut values[..16]);
                        (i16x16::from_slice(simd, &values[16..]) + b)
                            .store_slice(&mut values[16..]);
                    }
                }
                flush(simd, &mut small, output);
                thresholds.push(threshold);
            }
        }
        thresholds
    }
}

#[inline(always)]
fn flush<S: Simd>(simd: S, small: &mut [i16], output: &mut [i32]) {
    for (values, output) in small.chunks_exact_mut(8).zip(output.chunks_exact_mut(8)) {
        let (a, b) = i16x8::from_slice(simd, values).widen();
        (i32x4::from_slice(simd, &output[..4]) + a).store_slice(&mut output[..4]);
        (i32x4::from_slice(simd, &output[4..]) + b).store_slice(&mut output[4..]);
        values.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn votes_match_scalar_with_extremes_tails_and_decay() {
        let mut rng = crate::Rng(42);
        for terms in [0, 1, 2, 3, 4, 5, 63, 64, 65, 257, 4096] {
            let (rows, columns) = (21, 128);
            let xs: Vec<Vec<u64>> = (0..terms)
                .map(|_| (0..columns / 64).map(|_| rng.next()).collect())
                .collect();
            let zs: Vec<Vec<i16>> = (0..terms)
                .map(|_| {
                    (0..rows)
                        .map(|row| match row {
                            0 => 0,
                            1 => i16::MIN,
                            2 => i16::MAX,
                            3 => (rng.next() % 1024) as i16 - 512,
                            _ => rng.next() as i16,
                        })
                        .collect()
                })
                .collect();
            let xrefs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
            let zrefs: Vec<_> = zs.iter().map(Vec::as_slice).collect();
            let inputs = Inputs::new(&xrefs, columns);
            let mut actual: Vec<i32> = (0..rows * columns).map(|_| rng.next() as i32).collect();
            let mut expected = actual.clone();
            for row in 0..rows {
                for column in 0..columns {
                    let value = &mut expected[row * columns + column];
                    *value -= *value >> 6;
                    for (x, z) in xs.iter().zip(&zs) {
                        let sign = if crate::bit(x, column) { 1 } else { -1 };
                        *value = value.wrapping_add(z[row] as i32 * sign);
                    }
                }
            }
            let mut thresholds = inputs.accumulate(&zrefs, 0, &mut actual[..4 * columns], 6);
            thresholds.extend(inputs.accumulate(&zrefs, 4, &mut actual[4 * columns..], 6));
            assert_eq!(actual, expected, "terms={terms}");
            for row in 0..rows {
                assert_eq!(
                    thresholds[row],
                    zs.iter().map(|z| z[row] as i32).sum::<i32>()
                );
            }
        }
    }
}
