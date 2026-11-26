//! Autoregressive generation and teacher-forced passage scoring share one decoder.
//! When the tape fills, retain the last half and recompute its causal states.
use crate::{prose_codec::Codec, Model, Rng, Tape, L, T};
use std::io::{BufRead, Write};

struct Decoder<'a> {
    model: &'a Model,
    tape: Tape,
    symbols: Vec<u16>,
    logits: Vec<f64>,
    level: usize,
    lex: Option<(&'a crate::lexical::Layer, crate::lexical::History)>,
}

impl<'a> Decoder<'a> {
    fn new(model: &'a Model, level: usize, layer: Option<&'a crate::lexical::Layer>) -> Self {
        Self {
            model,
            tape: model.tape(),
            symbols: Vec::with_capacity(T),
            logits: vec![0.; model.v],
            level,
            lex: layer.map(|l| (l, crate::lexical::History::new(&l.shape))),
        }
    }
    fn push(&mut self, symbol: u16) {
        let mut start = self.symbols.len();
        if start == T {
            self.symbols.drain(..T / 2);
            start = 0;
        }
        self.symbols.push(symbol.into());
        let pos = self.symbols.len() - 1;
        self.model.forward_from(
            &self.symbols,
            &mut self.tape,
            0.,
            &mut Rng(0),
            &mut [0; 2 * L],
            start,
        );
        self.read_logits(pos, symbol);
    }

    fn read_logits(&mut self, pos: usize, symbol: u16) {
        self.model.logits(
            self.model
                .readin(&self.tape.xs, self.level, pos, &mut [0; 64]),
            &mut self.logits,
        );
        if self.model.skip.is_some() {
            for (logit, &base) in self
                .logits
                .iter_mut()
                .zip(&self.tape.skip[pos * self.model.v..(pos + 1) * self.model.v])
            {
                *logit += f64::from(base) * self.model.logit_scale();
            }
        }
        if let Some((layer, hist)) = &mut self.lex {
            hist.push(&layer.shape, symbol.into());
            layer.apply(hist, &mut self.logits, self.model.logit_scale());
        }
    }

    /// Score all positions sharing one causal tape together. At 32 symbols
    /// the generator drops 16 and recomputes the remaining context. Keep
    /// the identical boundary even when the prompt itself spans many tapes.
    fn score_passage(&mut self, prompt: &[u16], target: &[u16]) -> f64 {
        let codes = [prompt, target].concat();
        let mut pos = prompt.len() - 1;
        if let Some((layer, history)) = &mut self.lex {
            for &code in &prompt[..pos] {
                history.push(&layer.shape, code.into());
            }
        }
        let mut total = 0.;
        while pos + 1 < codes.len() {
            let begin = (pos / (T / 2)).saturating_sub(1) * (T / 2);
            let end = (begin + T).min(codes.len() - 1);
            self.model.forward_from(
                &codes[begin..end],
                &mut self.tape,
                0.,
                &mut Rng(0),
                &mut [0; 2 * L],
                0,
            );
            while pos < end {
                self.read_logits(pos - begin, codes[pos]);
                total += self.nll(codes[pos + 1]);
                pos += 1;
            }
        }
        total
    }

    fn nll(&self, next: u16) -> f64 {
        let max = self
            .logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        max - self.logits[usize::from(next)]
            + self
                .logits
                .iter()
                .map(|&x| (x - max).exp())
                .sum::<f64>()
                .ln()
    }

    fn draw(&self, temp: f64, top_p: f64, rng: &mut Rng) -> usize {
        let mut order: Vec<_> = (0..self.logits.len()).collect();
        order.sort_by(|&a, &b| self.logits[b].total_cmp(&self.logits[a]));
        if temp == 0. {
            return order[0];
        }
        let max = self.logits[order[0]];
        let weights: Vec<_> = order
            .iter()
            .map(|&i| ((self.logits[i] - max) / temp).exp())
            .collect();
        let cutoff = top_p * weights.iter().sum::<f64>();
        let mut z = 0.;
        for &w in &weights {
            z += w;
            if z >= cutoff {
                break;
            }
        }
        let mut value = rng.f() * z;
        for (&i, w) in order.iter().zip(weights) {
            value -= w;
            if value <= 0. {
                return i;
            }
        }
        unreachable!()
    }
}

pub fn run(model: &Model, chars: &[u8], kv: &std::collections::HashMap<String, String>) {
    let words = kv.get("wordcodec").map(|p| Codec::load(p));
    let codec = kv.get("codec").map(|p| Codec::load(p));
    if let Some(c) = &codec {
        assert!(chars.iter().copied().eq((0..c.symbols).map(|i| i as u8)));
    }
    let encode = |raw: &[u8]| match (&words, &codec) {
        (Some(w), _) => w.encode_pieces(raw),
        (_, Some(c)) => c.encode(raw).into_iter().map(u16::from).collect(),
        _ => raw
            .iter()
            .map(|b| chars.binary_search(b).expect("byte outside model alphabet") as u16)
            .collect(),
    };
    let level = if kv.contains_key("bypass") { 0 } else { L };
    let lex = kv
        .get("lex")
        .map(|p| crate::lexical::Layer::load(p, codec.as_ref().unwrap().signature));
    let mut d = Decoder::new(model, level, lex.as_ref());
    if let Some(file) = kv.get("passages") {
        // Each input line contains a hex-encoded prompt and target, separated by a tab.
        let unhex = |s: &str| -> Vec<u8> {
            assert!(s.is_ascii() && s.len() % 2 == 0);
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };
        for line in std::io::BufReader::new(std::fs::File::open(file).unwrap()).lines() {
            let line = line.unwrap();
            let (p, t) = line.split_once('\t').unwrap();
            let target = unhex(t);
            assert!(!p.is_empty() && !target.is_empty());
            d.symbols.clear();
            if let Some((l, h)) = &mut d.lex {
                *h = crate::lexical::History::new(&l.shape);
            }
            let prompt = encode(&unhex(p));
            let ids = encode(&target);
            let nll = if kv.get("streamscore").is_some_and(|v| v == "1") {
                for id in prompt {
                    d.push(id);
                }
                let mut total = 0.;
                for id in ids {
                    total += d.nll(id);
                    d.push(id);
                }
                total
            } else {
                d.score_passage(&prompt, &ids)
            };
            println!("{nll:.12} {}", target.len());
        }
        return;
    }
    let prompt = &kv["prompt"];
    assert!(!prompt.is_empty(), "provide a nonempty prompt");
    let temp = kv.get("temperature").map_or(0.8, |v| v.parse().unwrap());
    let top_p = kv.get("top_p").map_or(0.92, |v| v.parse().unwrap());
    assert!(f64::is_finite(temp) && temp >= 0. && top_p > 0. && top_p <= 1.);
    let bytes = kv
        .get("generate")
        .map_or(384, |v| v.parse::<usize>().unwrap());
    let limit = kv
        .get("max_new_tokens")
        .map(|n| n.parse::<usize>().expect("invalid token count"));
    let mut rng = Rng(kv.get("sample_seed").map_or(42, |v| v.parse().unwrap()));
    for id in encode(prompt.as_bytes()) {
        d.push(id);
    }
    let start = std::time::Instant::now();
    let mut prefix = None;
    let mut out = Vec::new();
    let mut generated = 0;
    while limit.map_or(out.len() < bytes, |n| generated < n) {
        generated += 1;
        let id = d.draw(temp, top_p, &mut rng);
        match (&words, &codec) {
            (Some(w), _) => out.extend_from_slice(&w.pieces()[id]),
            (_, Some(c)) => out.extend_from_slice(c.decode_symbol(&mut prefix, id)),
            _ => out.push(chars[id]),
        }
        d.push(id as u16);
    }
    if kv.get("timing").is_some_and(|v| v == "1") {
        eprintln!(
            "{} generated bytes in {:.9} s",
            out.len(),
            start.elapsed().as_secs_f64()
        );
    }
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(prompt.as_bytes()).unwrap();
    stdout.write_all(&out).unwrap();
    stdout.write_all(b"\n").unwrap();
}
