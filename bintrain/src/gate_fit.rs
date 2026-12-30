//! Fit output gates against the measured change in normalized byte loss.
//! Only temporary training statistics use floating point. The fitted rows
//! are standard packed sign matrices with integer thresholds.
use crate::{bit, Lin, Model, Rng, L, T};

fn gates(model: &mut Model, mlp: bool) -> &mut Lin {
    if mlp {
        &mut model.layers[0].m2
    } else {
        &mut model.layers[0].ao
    }
}

pub(super) fn set_row(lin: &mut Lin, row: usize, weights: &[u64]) {
    let offset = row * lin.b.wi;
    lin.b.w[offset..offset + weights.len()].copy_from_slice(weights);
    for i in 0..weights.len() * 64 {
        lin.b.s[offset * 64 + i] = if bit(weights, i) { 1 } else { -1 };
    }
}

pub fn fit(model: &mut Model, train: &[u16], rounds: usize, windows: usize) {
    assert!(L == 1 && crate::MH == 1 && matches!(model.rule, crate::Rule::Gate));
    assert!(model.unary_groups.is_some() && model.attention_channels == 0 && model.fin.is_none());
    let owners = model.unary_groups.clone().unwrap();
    let (d, v, w) = (model.d, model.v, model.w);
    assert!(owners.iter().all(|&j| usize::from(j) < v));
    for mlp in [false, true] {
        let lin = gates(model, mlp);
        let closed = -(lin.b.nb() as i32) - 1;
        lin.th[d..].fill(closed);
    }
    let step = 4. * model.logit_scale();
    let multiplier = [(-step).exp_m1(), step.exp_m1()];
    let mut rng = Rng(1287);
    let mut tp = model.tape();
    let mut p = vec![0.; v];
    assert!(windows >= 2);
    for mlp in [false, true] {
        let wi = gates(model, mlp).b.wi;
        let nb = wi * 64;
        let mut active = vec![false; d];
        for _ in 0..rounds {
            // Estimate E[(1_target - p) * hidden_sign]. A categorical
            // draw has expectation p and keeps this pass linear in width.
            let mut correlation = vec![0i32; v * d];
            let mut sums = vec![0i32; v];
            let mut hidden_sum = vec![0i32; d];
            let sample = windows / 2;
            let mut signs = vec![0i32; d];
            for _ in 0..sample {
                let s = rng.below(train.len() - T - 1);
                model.forward(&train[s..s + T], &mut tp, 0., &mut Rng(0), &mut [0; 2 * L]);
                for t in 0..T {
                    let h = if mlp { &tp.l[0].h } else { &tp.l[0].y };
                    crate::unpack(&h[t * w..(t + 1) * w], &mut signs);
                    for (sum, &x) in hidden_sum.iter_mut().zip(&signs) {
                        *sum += x;
                    }
                    let x = &tp.xs[(L * T + t) * w..(L * T + t + 1) * w];
                    model.logits(x, &mut p);
                    let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    for a in &mut p {
                        *a = (*a - max).exp();
                    }
                    let z = p.iter().sum::<f64>();
                    let target = usize::from(train[s + t + 1]);
                    for _ in 0..3 {
                        let mut draw = rng.f() * z;
                        let neg = p
                            .iter()
                            .position(|a| {
                                draw -= a;
                                draw <= 0.
                            })
                            .unwrap_or(v - 1);
                        if neg == target {
                            continue;
                        }
                        for (j, sgn) in [(target, 1), (neg, -1)] {
                            sums[j] += sgn;
                            for (m, &val) in correlation[j * d..(j + 1) * d].iter_mut().zip(&signs)
                            {
                                *m += sgn * val;
                            }
                        }
                    }
                }
            }
            let proto: Vec<_> = (0..v * w)
                .map(|jw| {
                    let (j, word) = (jw / w, jw % w);
                    (0..64).fold(0, |bits, b| {
                        let i = word * 64 + b;
                        let score = i64::from(correlation[j * d + i]) * (sample * T) as i64
                            - i64::from(sums[j]) * i64::from(hidden_sum[i]);
                        bits | (u64::from(score >= 0) << b)
                    })
                })
                .collect();
            // Histogram the exact cross-entropy gain for setting a lane
            // to +1 or -1 at each Hamming distance from its prototype.
            let mut hist = vec![[0.; 2]; d * (nb + 1)];
            let mut gains = vec![[0.; 2]; v];
            for _ in 0..windows {
                let s = rng.below(train.len() - T - 1);
                model.forward(&train[s..s + T], &mut tp, 0., &mut Rng(0), &mut [0; 2 * L]);
                for t in 0..T {
                    let h = if mlp { &tp.l[0].h } else { &tp.l[0].y };
                    let x = &tp.xs[(L * T + t) * w..(L * T + t + 1) * w];
                    model.logits(x, &mut p);
                    let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    for a in &mut p {
                        *a = (*a - hi).exp();
                    }
                    let z = p.iter().sum::<f64>();
                    for (j, &prob) in p.iter().enumerate() {
                        let y = if j == usize::from(train[s + t + 1]) {
                            step
                        } else {
                            0.
                        };
                        gains[j] = [
                            -y - (1. + (prob / z) * multiplier[0]).ln(),
                            y - (1. + (prob / z) * multiplier[1]).ln(),
                        ];
                    }
                    for b in 0..d {
                        if active[b] {
                            continue;
                        }
                        let j = usize::from(owners[b]);
                        let first = (b / 64 * wi) % w;
                        let dist = (0..wi)
                            .map(|i| {
                                let word = (first + i) % w;
                                (proto[j * w + word] ^ h[t * w + word]).count_ones() as usize
                            })
                            .sum::<usize>();
                        let up = usize::from(!bit(x, b));
                        hist[b * (nb + 1) + dist][up] += gains[j][up];
                    }
                }
            }
            let mut choices = vec![None; v];
            let mut scores = vec![4.; v]; // minimum gain over the training sample
            for b in 0..d {
                if active[b] {
                    continue;
                }
                let j = usize::from(owners[b]);
                let row = &hist[b * (nb + 1)..(b + 1) * (nb + 1)];
                for up in [false, true] {
                    let mut gain = 0.;
                    for k in 0..=nb {
                        let dist = if up { k } else { nb - k };
                        gain += row[dist][usize::from(up)];
                        if gain > scores[j] {
                            scores[j] = gain;
                            choices[j] = Some((b, up, k));
                        }
                    }
                }
            }
            let lin = gates(model, mlp);
            for (j, choice) in choices.into_iter().enumerate() {
                let Some((b, up, k)) = choice else { continue };
                active[b] = true;
                let row: Vec<_> = (0..wi)
                    .map(|i| {
                        let word = proto[j * w + (b / 64 * wi + i) % w];
                        if up {
                            word
                        } else {
                            !word
                        }
                    })
                    .collect();
                set_row(lin, d + b, &row);
                lin.th[d + b] = 2 * k as i32 - nb as i32;
                lin.th[b] = if up { nb as i32 + 1 } else { -(nb as i32) - 1 };
            }
        }
    }
}
