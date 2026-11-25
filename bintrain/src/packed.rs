use fearless_simd::{dispatch, i32x8, prelude::*, Level};

/// Pack the signs of 64 thresholded dot products and their backward windows.
pub fn thresholds(distances: &[u32; 64], biases: &[i32], bits: i32, window: i32) -> (u64, u64) {
    dispatch!(Level::new(), simd => threshold_simd(simd, distances, biases, bits, window))
}

#[inline(always)]
fn threshold_simd<S: Simd>(
    simd: S,
    distances: &[u32; 64],
    biases: &[i32],
    bits: i32,
    window: i32,
) -> (u64, u64) {
    let mut output = 0;
    let mut near = 0;
    for (group, (distance, bias)) in distances
        .chunks_exact(8)
        .zip(biases.chunks_exact(8))
        .enumerate()
    {
        let distance: i32x8<S> = fearless_simd::u32x8::from_slice(simd, distance).bitcast();
        let pre = i32x8::from_slice(simd, bias) + bits - distance - distance;
        output |= pre.simd_ge(0).to_bitmask() << (8 * group);
        near |= pre.abs().simd_le(window).to_bitmask() << (8 * group);
    }
    (output, near)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_threshold_ties_and_lane_order() {
        let distances = std::array::from_fn(|i| (5 * i % 23) as u32);
        let biases: Vec<_> = (0..64).map(|i| (3 * i % 11) - 4).collect();
        for window in [0, 1, 2, 8, 64] {
            let (output, near) = thresholds(&distances, &biases, 24, window);
            for i in 0..64 {
                let pre = 24 - 2 * distances[i] as i32 + biases[i];
                assert_eq!((output >> i) & 1, (pre >= 0) as u64);
                assert_eq!((near >> i) & 1, (pre.abs() <= window) as u64);
            }
        }
    }
}
