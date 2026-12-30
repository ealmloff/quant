//! A product of two binary models, combined only in the terminal readout.
use crate::{Model, Rng, L, T};
use std::time::Instant;

// Normalize at the vocabulary output, after both models have finished
// their binary forward passes. Return log probabilities in nats.
fn combine(transformer: &[f64], gates: &[f64], share: f64, out: &mut [f64]) {
    for ((v, &t), &g) in out.iter_mut().zip(transformer).zip(gates) {
        *v = share * t + (1. - share) * g.max(f64::MIN_POSITIVE).ln();
    }
    let max = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let norm = max + out.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
    for v in out {
        *v -= norm;
    }
}

pub fn score(
    model: &Model,
    suffix: &bintrain::suffix::Model,
    data: &[u16],
    starts: &[usize],
    shares: &[f64],
    bench: usize,
) {
    assert!(shares.iter().all(|s| (0.0..=1.0).contains(s)));
    let mut tape = model.tape();
    let mut transformer = vec![0.; model.v];
    let mut gates = vec![0.; model.v];
    let mut out = vec![0.; model.v];
    let mut chars = [0; T];
    let mut sums = vec![0.; shares.len()];
    let clock = Instant::now();
    for &s in starts
        .iter()
        .cycle()
        .take(if bench > 0 { bench } else { starts.len() })
    {
        model.forward(
            &data[s..s + T],
            &mut tape,
            0.0,
            &mut Rng(0),
            &mut [0; 2 * L],
        );
        for p in 0..T {
            chars[p] = suffix.vocab[data[s + p] as usize];
            let mut buf = [0; 64];
            model.logits(model.readin(&tape.xs, L, p, &mut buf), &mut transformer);
            suffix.distribution(&chars[..=p], &mut gates);
            let y = data[s + p + 1] as usize;
            for (&a, sum) in shares.iter().zip(&mut sums) {
                combine(&transformer, &gates, a, &mut out);
                *sum -= out[y];
            }
        }
    }
    if bench > 0 {
        println!(
            "joint_us_tok {:.3}",
            clock.elapsed().as_secs_f64() * 1e6 / (bench * T) as f64
        );
        return;
    }
    for (&a, sum) in shares.iter().zip(sums) {
        println!(
            "transformer_share {a} loss {:.8}",
            sum / (starts.len() * T) as f64
        );
    }
}

pub fn generate(
    model: &Model,
    suffix: &bintrain::suffix::Model,
    prompt: &str,
    n: usize,
    share: f64,
) {
    assert!(!prompt.is_empty() && (0.0..=1.0).contains(&share));
    let mut bytes = prompt.as_bytes().to_vec();
    let mut ids: Vec<_> = bytes
        .iter()
        .map(|c| {
            suffix
                .vocab
                .binary_search(c)
                .expect("unknown prompt character") as u16
        })
        .collect();
    let mut tape = model.tape();
    let mut rng = Rng(99);
    let (mut t, mut g, mut out) = (vec![0.; model.v], vec![0.; model.v], vec![0.; model.v]);
    for _ in 0..n {
        let start = ids.len().saturating_sub(T);
        let context = &ids[start..];
        let mut block = [0u16; T];
        block[..context.len()].copy_from_slice(context);
        model.forward(&block, &mut tape, 0.0, &mut Rng(0), &mut [0; 2 * L]);
        model.logits(
            model.readin(&tape.xs, L, context.len() - 1, &mut [0; 64]),
            &mut t,
        );
        suffix.distribution(&bytes[start..], &mut g);
        combine(&t, &g, share, &mut out);
        let mut u = rng.f();
        let ix = out
            .iter()
            .position(|x| {
                u -= x.exp();
                u <= 0.0
            })
            .unwrap_or(model.v - 1);
        ids.push(ix as u16);
        bytes.push(suffix.vocab[ix]);
    }
    println!("{}", String::from_utf8_lossy(&bytes));
}
