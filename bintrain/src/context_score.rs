//! Score all 32 next-byte distributions from a fresh context at each window.
use crate::{fp4_inference, Model, Rng, L, T};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};
pub fn score(
    model: &Model,
    mut control: Option<fp4_inference::Transformer>,
    text: &[u16],
    starts: &[usize],
    out: Option<&String>,
    read_level: usize,
) {
    let dict = model
        .context_vocab
        .as_ref()
        .expect("context scoring requires contexts");
    let mut tape = model.tape();
    let mut probs = vec![0.; model.v];
    let mut losses = Vec::with_capacity(starts.len());
    let start = Instant::now();
    for &s in starts {
        let tokens = &text[s..s + T];
        let mut loss = 0.;
        if let Some(c) = control.as_mut() {
            let mut ids = [0u16; T];
            for p in 0..T {
                ids[p] = u16::try_from(dict.classes[dict.row(tokens, p)]).unwrap();
                c.distribution(&ids[..=p], &mut probs);
                assert!((probs.iter().sum::<f64>() - 1.).abs() < 1e-8);
                loss -= probs[usize::from(text[s + p + 1])].ln();
            }
        } else {
            model.forward(tokens, &mut tape, 0., &mut Rng(0), &mut [0; 2 * L]);
            for p in 0..T {
                let mut buf = [0; 64];
                model.logits(model.readin(&tape.xs, read_level, p, &mut buf), &mut probs);
                let hi = probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                probs.iter_mut().for_each(|x| *x = (*x - hi).exp());
                let z = probs.iter().sum::<f64>();
                probs.iter_mut().for_each(|x| *x /= z);
                assert!((probs.iter().sum::<f64>() - 1.).abs() < 1e-8);
                loss -= probs[usize::from(text[s + p + 1])].ln();
            }
        }
        losses.push(loss / T as f64);
    }
    let elapsed = start.elapsed().as_secs_f64();
    if let Some(path) = out {
        let mut output = BufWriter::new(File::create(path).unwrap());
        for (&s, &loss) in starts.iter().zip(&losses) {
            writeln!(output, "{s} {loss:.12}").unwrap();
        }
    }
    println!(
        "byte_loss {:.8} windows {} distribution_us_char {:.3}",
        losses.iter().sum::<f64>() / losses.len() as f64,
        starts.len(),
        elapsed * 1e6 / (T * starts.len()) as f64
    );
}
