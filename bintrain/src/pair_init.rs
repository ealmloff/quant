//! Fit the input and output bits before sequence training using adjacent tokens.
use crate::{BitT, Model, Rng};

fn set_bit(table: &mut BitT, row: usize, bit: usize, sign: i32) {
    let index = row * table.nb() + bit;
    if i32::from(table.s[index]) != sign {
        table.flip(index);
    }
}

/// At each bit the logit increment is alpha*x_i*y_j, x_i,y_j in {-1,1}.
/// Holding y or x fixed, sign of the summed residual maximizes the linear
/// improvement for the other factor. Refresh the full softmax after each bit.
pub fn fit(model: &mut Model, tokens: &[u16], ends: &[usize], rounds: usize, rng: &mut Rng) {
    assert!(rounds > 0 && model.fin.is_none() && model.embedding.max_order == 1);
    assert!(model.embedding.lags.iter().all(|lag| *lag == 0));
    let v = model.v;
    let n = model.context_vocab.as_ref().map_or(v, |dict| dict.len());
    let source_rows = model
        .context_vocab
        .as_ref()
        .map_or(v, |dict| dict.parents.len());
    let size = source_rows.checked_mul(v).expect("pair table size");
    let mut counts = vec![0u32; size];
    let mut usage = vec![0u32; source_rows];
    let mut start = 0;
    for &end in ends {
        let end = end.min(tokens.len());
        let segment = &tokens[start..end];
        for (p, pair) in segment.windows(2).enumerate() {
            let mut row = model
                .context_vocab
                .as_ref()
                .map_or(usize::from(pair[0]), |dict| dict.row(segment, p));
            usage[row] += 1;
            loop {
                counts[row * v + usize::from(pair[1])] += 1;
                if let Some(dict) = &model.context_vocab {
                    if dict.parents[row] != row {
                        row = dict.parents[row];
                        continue;
                    }
                }
                break;
            }
        }
        start = end;
    }
    let scale = model.logit_scale() as f32;
    let prior: Vec<f32> = model.hb.iter().map(|b| (scale * *b as f32).exp()).collect();
    let mut targets: Vec<f32> = counts.iter().map(|&c| c as f32).collect();
    if let Some(dict) = &model.context_vocab {
        for row in v..source_rows {
            let parent = dict.parents[row];
            let back = &counts[parent * v..(parent + 1) * v];
            let total = back.iter().copied().sum::<u32>().max(1) as f32;
            let seen = counts[row * v..(row + 1) * v]
                .iter()
                .filter(|c| **c > 0)
                .count() as f32;
            for (t, &b) in targets[row * v..(row + 1) * v].iter_mut().zip(back) {
                *t += (seen + 2.) * b as f32 / total;
            }
        }
    }
    if let Some(dict) = &model.context_vocab {
        if n < source_rows {
            let mut merged = vec![0.; n * v];
            for (i, obs) in targets.chunks_exact(v).enumerate() {
                let cl = dict.classes[i];
                let factor = (usage[i] + 1) as f32 / obs.iter().sum::<f32>().max(1.);
                for (x, y) in merged[cl * v..(cl + 1) * v].iter_mut().zip(obs) {
                    *x += factor * y;
                }
            }
            targets = merged;
        }
    }
    let mut mass = prior.repeat(n);
    let mut residual = vec![0i32; n * v];
    let factors = [(-scale).exp(), scale.exp()];
    let mut input = vec![1i32; n];
    let mut output = vec![1i32; v];
    let mut votes = vec![0i64; v];
    for bit in 0..model.d {
        for ((probs, observed), row) in mass
            .chunks_exact(v)
            .zip(targets.chunks_exact(v))
            .zip(residual.chunks_exact_mut(v))
        {
            let total = observed.iter().sum::<f32>();
            let normalizer = total / probs.iter().sum::<f32>();
            for ((g, p), c) in row.iter_mut().zip(probs).zip(observed) {
                *g = (1024.0 * (*c as f32 - normalizer * p)).round() as i32;
            }
        }
        for y in &mut output {
            *y = if rng.next() & 1 == 0 { -1 } else { 1 };
        }
        for _ in 0..rounds {
            votes.fill(0);
            for (x, row) in input.iter_mut().zip(residual.chunks_exact(v)) {
                let sum: i64 = row
                    .iter()
                    .zip(&output)
                    .map(|(&g, &y)| i64::from(g) * i64::from(y))
                    .sum();
                *x = if sum >= 0 { 1 } else { -1 };
                for (vote, &g) in votes.iter_mut().zip(row) {
                    *vote += i64::from(*x) * i64::from(g);
                }
            }
            for (y, vote) in output.iter_mut().zip(&votes) {
                *y = if *vote >= 0 { 1 } else { -1 };
            }
        }
        for (i, &y) in output.iter().enumerate() {
            set_bit(&mut model.head, i, bit, y);
        }
        for i in 0..n {
            set_bit(&mut model.emb, i, bit, input[i]);
            for (p, &y) in mass[i * v..(i + 1) * v].iter_mut().zip(&output) {
                *p *= factors[usize::from(input[i] == y)];
            }
        }
    }
    if model.context_vocab.is_some() {
        // With output signs fixed, a single input bit changes every logit by
        // +/-2*scale. Evaluate its exact multinomial likelihood difference.
        let lo = (-2. * scale).exp();
        let hi = 1. / lo;
        for i in 0..n {
            let observed = &targets[i * v..(i + 1) * v];
            let total = observed.iter().sum::<f32>();
            if total == 0. {
                continue;
            }
            let probs = &mut mass[i * v..(i + 1) * v];
            for _ in 0..4 {
                let mut changes = 0;
                for bit in 0..model.d {
                    let s = model.emb.s[i * model.d + bit];
                    let (mut aligned, mut positive, mut z) = (0., 0., 0.);
                    for j in 0..v {
                        z += probs[j];
                        if model.head.s[j * model.d + bit] == s {
                            aligned += probs[j];
                            positive += observed[j];
                        }
                    }
                    let delta = ((lo * aligned + hi * (z - aligned)) / z).ln()
                        + 2. * scale * (2. * positive / total - 1.);
                    if delta < -1e-6 {
                        model.emb.flip(i * model.d + bit);
                        changes += 1;
                        for j in 0..v {
                            probs[j] *= if model.head.s[j * model.d + bit] == s {
                                lo
                            } else {
                                hi
                            };
                        }
                    }
                }
                if changes == 0 {
                    break;
                }
            }
        }
    }
}
