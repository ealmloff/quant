//! Paired next-character evaluation with natural contexts that have the same suffix.
use crate::{Model, Rng, Tape, H, L, T};
use std::collections::HashMap;

const DONORS: usize = 4;
const CLUSTER: usize = 1024;

fn final_loss(
    model: &Model,
    tape: &mut Tape,
    context: &[u16],
    target: u16,
    logits: &mut [f64],
) -> f64 {
    model.forward(context, tape, 0.0, &mut Rng(0), &mut [0; 2 * L]);
    let mut scratch = [0; 64];
    model.logits(model.readin(&tape.xs, L, T - 1, &mut scratch), logits);
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max - logits[target as usize] + logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
}

/// The sorted starts before and after the exclusion zone form a single
/// logical array. Sample uniformly without inspecting any following label.
fn donor(starts: &[usize], start: usize, rng: &mut Rng) -> Option<usize> {
    let left = starts.partition_point(|&s| s + T < start);
    let right = starts.partition_point(|&s| s <= start + T);
    let count = left + starts.len() - right;
    if count == 0 {
        return None;
    }
    let i = rng.below(count);
    Some(if i < left {
        starts[i]
    } else {
        starts[right + i - left]
    })
}

pub fn run(model: &Model, validation: &[u16], suffix_len: usize) {
    assert!((1..T).contains(&suffix_len));
    let mut starts_by_suffix = HashMap::<&[u16], Vec<usize>>::new();
    for start in 0..validation.len() - T {
        starts_by_suffix
            .entry(&validation[start + T - suffix_len..start + T])
            .or_default()
            .push(start);
    }
    let mut rng = Rng(271828);
    let mut tape = model.tape();
    let mut logits = vec![0.0; model.v];
    let mut intact_logits = vec![0.0; model.v];
    let mut changed_logits = 0;
    let mut empty_heads = 0;
    let mut total_heads = 0;
    let mut losses = [0.0; 2];
    let mut clusters = vec![(0.0, 0usize); validation.len().div_ceil(CLUSTER)];
    let (mut eligible, mut total) = (0, 0);
    for start in (0..validation.len() - T).step_by(T) {
        total += 1;
        let suffix = &validation[start + T - suffix_len..start + T];
        let starts = &starts_by_suffix[suffix];
        let Some(first) = donor(starts, start, &mut rng) else {
            continue;
        };
        let target = validation[start + T];
        let intact = final_loss(
            model,
            &mut tape,
            &validation[start..start + T],
            target,
            &mut logits,
        );
        intact_logits.copy_from_slice(&logits);
        for layer in &tape.l {
            let heads = &layer.sel[(T - 1) * H..T * H];
            empty_heads += heads.iter().filter(|&&mask| mask == 0).count();
            total_heads += heads.len();
        }
        let mut swapped = 0.0;
        for i in 0..DONORS {
            let d = if i == 0 {
                first
            } else {
                donor(starts, start, &mut rng).unwrap()
            };
            swapped += final_loss(model, &mut tape, &validation[d..d + T], target, &mut logits);
            changed_logits += usize::from(logits != intact_logits);
        }
        swapped /= DONORS as f64;
        losses[0] += intact;
        losses[1] += swapped;
        let cluster = &mut clusters[start / CLUSTER];
        cluster.0 += swapped - intact;
        cluster.1 += 1;
        eligible += 1;
    }
    assert!(eligible > 0, "no repeated eligible suffix in validation");
    let n = eligible as f64;
    let delta = (losses[1] - losses[0]) / n;
    let groups = clusters.iter().filter(|c| c.1 > 0).count() as f64;
    let ss: f64 = clusters
        .iter()
        .map(|&(sum, size)| (sum - size as f64 * delta).powi(2))
        .sum();
    let half_width = 1.96 * (ss * groups / (groups - 1.0).max(1.0)).sqrt() / n;
    println!("{{\"suffix\":{suffix_len},\"donors\":{DONORS},\"eligible\":{eligible},\"total\":{total},\"changed_logits\":{changed_logits},\"empty_heads\":{empty_heads},\"total_heads\":{total_heads},\"cluster_chars\":{CLUSTER},\"intact\":{:.6},\"swapped\":{:.6},\"delta\":{delta:.6},\"ci95_half_width\":{half_width:.6}}}", losses[0]/n, losses[1]/n);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn excludes_overlapping_contexts_and_their_targets() {
        let mut rng = Rng(42);
        let p = 2 * T;
        assert_eq!(donor(&[p - T, p, p + T], p, &mut rng), None);
        for _ in 0..20 {
            assert!([p - T - 1, p + T + 1]
                .contains(&donor(&[p - T - 1, p - T, p, p + T, p + T + 1], p, &mut rng).unwrap()));
        }
    }

    #[test]
    fn empty_head_fallback_retrieves_the_best_causal_value() {
        if L == 0 {
            return;
        }
        let mut model = Model::new(
            64,
            8,
            crate::Rule::Gate,
            1.0,
            0,
            crate::embedding::Layout::new(1, 8, 1, 0),
            &mut Rng(1),
        );
        let tokens: Vec<u16> = (0..T).map(|i| (i % 8) as u16).collect();
        let mut tape = model.tape();
        model.layers[0].att[..H].fill(1024);
        for h in 0..H {
            model.layers[0].att[H + h * T + 1] = 256;
        }
        model.forward(&tokens, &mut tape, 0.0, &mut Rng(0), &mut [0; 2 * L]);
        assert!(tape.l[0].sel.iter().all(|&mask| mask == 0));
        assert!(tape.l[0].y.iter().all(|&value| value == u64::MAX));
        model.attention_fallback = true;
        model.forward(&tokens, &mut tape, 0.0, &mut Rng(0), &mut [0; 2 * L]);
        for p in 0..T {
            let j = p.saturating_sub(1);
            assert!(tape.l[0].sel[p * H..(p + 1) * H]
                .iter()
                .all(|&mask| mask == 1 << j));
            assert_eq!(tape.l[0].y[p], tape.l[0].q[3 * j + 2]);
        }
    }
}
