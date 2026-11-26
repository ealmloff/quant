//! A fallback head picks a single key when no score crosses its threshold.
//! In this regime a change in the *ordering* can change the output while a
//! threshold derivative is zero. Compare the two leading candidates directly.
use crate::BitT;

pub fn route_vote(signal: &[i32], winner: u64, runner: u64) -> i32 {
    let mut diff = 0;
    for (lane, &gradient) in signal.iter().enumerate() {
        let delta = ((winner >> lane) & 1) as i32 - ((runner >> lane) & 1) as i32;
        diff += gradient * delta;
    }
    crate::rsh(diff, 2)
}

// Rank the three projections independently so different score units for
// routing and value gradients do not implicitly set the routing flip budget.
pub fn update(bits: &mut BitT, votes: &mut [i32], k: usize) -> usize {
    assert!(bits.m.is_empty());
    assert_eq!(bits.rows % 3, 0);
    let len = votes.len() / 3;
    let mut flips = 0;
    for (group, chunk) in votes.chunks_exact_mut(len).enumerate() {
        let offset = group * len;
        let mut scores: Vec<i32> = chunk
            .iter()
            .zip(&bits.s[offset..])
            .map(|(&v, &w)| if w > 0 { v } else { v.saturating_neg() })
            .collect();
        let quota = (k / 3 + usize::from(group < k % 3)).min(len);
        if quota == 0 {
            continue;
        }
        let cutoff = (*scores.select_nth_unstable(len - quota).1).max(1);
        let mut ties = quota.saturating_sub(scores.iter().filter(|&&s| s > cutoff).count());
        for (i, v) in chunk.iter_mut().enumerate() {
            let j = offset + i;
            let score = if bits.s[j] > 0 {
                *v
            } else {
                v.saturating_neg()
            };
            if score > cutoff || (score == cutoff && ties > 0) {
                if score == cutoff {
                    ties -= 1;
                }
                bits.flip(j);
                *v = 0;
                flips += 1;
            }
        }
    }
    flips
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranking_uses_difference_of_candidate_values() {
        let g = [12, 8, -4];
        assert_eq!(route_vote(&g, 0b011, 0b101), 3);
        assert_eq!(route_vote(&g, 0b101, 0b011), -3);
    }
    #[test]
    fn projection_quotas_survive_different_scales() {
        let mut bits = BitT::new(3, 1, &mut crate::Rng(27));
        let before = bits.w.clone();
        let mut votes: Vec<_> = bits
            .s
            .iter()
            .enumerate()
            .map(|(i, &w)| i32::from(w) * (1 + (i / 64) as i32 * 20))
            .collect();
        assert_eq!(update(&mut bits, &mut votes, 6), 6);
        for (a, b) in bits.w.iter().zip(before) {
            assert_eq!((a ^ b).count_ones(), 2);
        }
    }
}

// Train one head to retrieve an earlier occurrence of the next piece. The
// labels are available only during training. The other heads receive the LM
// gradient alone. Two-token neighbors are excluded to focus on longer lags.
pub fn recall_loss(
    model: &crate::Model,
    layer: usize,
    tokens: &[u16],
    tape: &crate::LT,
    gradients: &mut [i32],
    offsets: &mut [i32],
    strength: i32,
) {
    use crate::{H, T};
    let (d, w, dh) = (model.d, model.w, model.d / H);
    let h = H - 1;
    let distance_bias = H + h * T;
    let bias = &model.layers[layer].att[distance_bias..distance_bias + T];
    let vector = |p, kind| model.part(&tape.q[p * 3 * w..], kind, h);
    for p in 3..T {
        let query = vector(p, 0);
        let rank =
            |j: usize| dh as i32 - 2 * (query ^ vector(j, 1)).count_ones() as i32 + bias[p - j];
        let mut positive = None;
        let mut negative = None;
        for (j, &token) in tokens[..p - 1].iter().enumerate() {
            let best = if token == tokens[p + 1] {
                &mut positive
            } else {
                &mut negative
            };
            let score = rank(j);
            if best.is_none_or(|(s, _)| score >= s) {
                *best = Some((score, j));
            }
        }
        let (Some((ps, pi)), Some((ns, ni))) = (positive, negative) else {
            continue;
        };
        if ps >= ns + 4 {
            continue;
        }
        let pk = vector(pi, 1);
        let nk = vector(ni, 1);
        for lane in 0..dh {
            let q = if query >> lane & 1 != 0 {
                strength
            } else {
                -strength
            };
            let delta = ((nk >> lane & 1) as i32 - (pk >> lane & 1) as i32) * 2;
            gradients[p * 3 * d + h * dh + lane] += strength * delta;
            gradients[pi * 3 * d + d + h * dh + lane] -= q;
            gradients[ni * 3 * d + d + h * dh + lane] += q;
        }
        offsets[distance_bias + p - pi] -= strength;
        offsets[distance_bias + p - ni] += strength;
    }
}
