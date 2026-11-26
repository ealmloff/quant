//! A byte-preserving unigram vocabulary and a causal byte decoder for a
//! transformer trained to predict pieces. All trained BOS-model probabilities,
//! including the left edge of a window, come from its vocabulary head.
use crate::{Model, Rng, Tape, L, T};
use std::{collections::HashSet, fs, time::Instant};

pub struct Pieces {
    pub words: Vec<Vec<u8>>,
    scores: Vec<i16>,
    by_first: Vec<Vec<usize>>,
    signature: u64,
    ranges: Vec<(usize, std::ops::Range<usize>)>,
}

impl Pieces {
    pub fn load(path: &str, alphabet: &[u8]) -> Self {
        Self::parse(&fs::read(path).expect("read tokenizer"), alphabet)
    }

    fn parse(bytes: &[u8], alphabet: &[u8]) -> Self {
        let expanded;
        let bytes = if let Some(mut records) = bytes.strip_prefix(b"UNI2") {
            let mut raw = b"UNI1".to_vec();
            let mut prev = Vec::new();
            while !records.is_empty() {
                assert!(records.len() >= 4, "truncated front-coded record");
                let (prefix, tail) = (usize::from(records[0]), usize::from(records[1]));
                assert!(
                    prefix <= prev.len()
                        && prefix + tail <= T
                        && tail > 0
                        && records.len() >= 4 + tail
                );
                prev.truncate(prefix);
                prev.extend_from_slice(&records[4..4 + tail]);
                raw.push(prev.len() as u8);
                raw.extend_from_slice(&records[2..4]);
                raw.extend_from_slice(&prev);
                records = &records[4 + tail..];
            }
            expanded = raw;
            expanded.as_slice()
        } else {
            bytes
        };
        let mut data = bytes
            .strip_prefix(b"UNI1")
            .expect("invalid tokenizer format");
        let mut words = Vec::new();
        let mut scores = Vec::new();
        let mut by_first = vec![Vec::new(); 256];
        let mut seen = HashSet::new();
        while !data.is_empty() {
            let n = usize::from(data[0]);
            assert!(
                n > 0 && n <= T && data.len() >= 3 + n,
                "invalid piece length"
            );
            let word = &data[3..3 + n];
            assert!(seen.insert(word), "duplicate piece");
            by_first[usize::from(word[0])].push(words.len());
            words.push(word.to_vec());
            scores.push(i16::from_le_bytes([data[1], data[2]]));
            data = &data[3 + n..];
        }
        assert!(words.len() <= usize::from(u16::MAX));
        assert!(alphabet
            .iter()
            .all(|b| seen.contains(std::slice::from_ref(b))));
        let signature = bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        let mut ranges = Vec::new();
        let mut i = 0;
        while i < words.len() {
            let b = words[i][0];
            let mut j = i + 1;
            while j < words.len() && words[j][0] == b {
                j += 1;
            }
            ranges.push((usize::from(b), i..j));
            i = j;
        }
        Self {
            words,
            ranges,
            scores,
            by_first,
            signature,
        }
    }

    pub fn signature(&self) -> u64 {
        self.signature
    }

    pub fn encode(&self, text: &[u8]) -> Vec<u16> {
        let mut best = vec![(i64::MIN, 0u16); text.len() + 1];
        best[0].0 = 0;
        for (i, &byte) in text.iter().enumerate() {
            for &id in &self.by_first[usize::from(byte)] {
                let word = &self.words[id];
                if text[i..].starts_with(word) {
                    let score = best[i].0 + i64::from(self.scores[id]);
                    if score > best[i + word.len()].0 {
                        best[i + word.len()] = (score, id as u16);
                    }
                }
            }
        }
        let mut ids = Vec::new();
        let mut end = text.len();
        while end > 0 {
            let id = best[end].1;
            ids.push(id);
            end -= self.words[usize::from(id)].len();
        }
        ids.reverse();
        ids
    }

    /// Backward log partition function and forward sampling from the unigram
    /// segmentation posterior. Subtract the maximum before exponentiation.
    pub fn sample(&self, text: &[u8], temperature: f64, rng: &mut Rng) -> Vec<u16> {
        assert!(temperature > 0.);
        let mut log_z = vec![0.; text.len() + 1];
        let mut paths = vec![0u16; text.len()];
        let scale = 1. / (256. * temperature);
        let mut candidates = Vec::new();
        for i in (0..text.len()).rev() {
            candidates.clear();
            for &id in &self.by_first[usize::from(text[i])] {
                let word = &self.words[id];
                if text[i..].starts_with(word) {
                    candidates.push((
                        id,
                        scale * f64::from(self.scores[id]) + log_z[i + word.len()],
                    ));
                }
            }
            let peak = candidates
                .iter()
                .map(|p| p.1)
                .fold(f64::NEG_INFINITY, f64::max);
            for (_, w) in &mut candidates {
                *w = (*w - peak).exp();
            }
            let sum = candidates.iter().map(|p| p.1).sum::<f64>();
            log_z[i] = peak + sum.ln();
            let mut draw = rng.f() * sum;
            for &(id, weight) in &candidates {
                draw -= weight;
                if draw <= 0. {
                    paths[i] = id as u16;
                    break;
                }
            }
        }
        let mut ids = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let id = paths[i];
            ids.push(id);
            i += self.words[usize::from(id)].len();
        }
        ids
    }

    fn initial(&self, bos: bool, predict: &mut impl FnMut(&[u16], &mut [f64])) -> Vec<Path> {
        let mut probs = vec![0.; self.words.len()];
        if bos {
            predict(&[self.words.len() as u16], &mut probs);
        } else {
            for (p, &s) in probs.iter_mut().zip(&self.scores) {
                *p = (f64::from(s) / 256.).exp();
            }
        }
        // A random byte is equally likely to occupy each offset of a piece.
        // Longer pieces therefore have proportionally more initial states.
        let z: f64 = probs
            .iter()
            .zip(&self.words)
            .map(|(p, w)| p * w.len() as f64)
            .sum();
        self.words
            .iter()
            .enumerate()
            .flat_map(|(id, word)| {
                let mass = probs[id] / z;
                (0..word.len()).map(move |offset| Path {
                    id: id as u16,
                    offset,
                    parent: 0,
                    mass,
                })
            })
            .collect()
    }

    pub fn score(
        &self,
        bos: bool,
        m: &Model,
        text: &[u8],
        starts: &[usize],
        out: Option<&String>,
        beam: usize,
    ) -> f64 {
        let mut tape = m.tape();
        let mut cache = Softmax::new(m);
        self.score_with(bos, text, starts, out, beam, |ctx, p| {
            cache.predict(m, &mut tape, ctx, p)
        })
    }

    pub fn score_with(
        &self,
        bos: bool,
        text: &[u8],
        starts: &[usize],
        out: Option<&String>,
        beam: usize,
        mut predict: impl FnMut(&[u16], &mut [f64]),
    ) -> f64 {
        assert!(!starts.is_empty() && beam > 0);
        let initial = self.initial(bos, &mut predict);
        let mut fast = OneBeam::new(self, &initial);
        let mut rows = String::new();
        let mut total = 0.;
        let start = Instant::now();
        for &s in starts {
            let window = &text[s..s + T + 1];
            let mut loss = 0.;
            let observe = |i: usize, dist: &[f64; 256]| {
                let byte = window[i];
                if i > 0 {
                    loss -= dist[usize::from(byte)].ln();
                }
                byte
            };
            if beam == 1 {
                fast.decode(window.len(), &mut predict, observe);
            } else {
                self.decode(&initial, beam, window.len(), &mut predict, observe);
            }
            total += loss;
            if out.is_some() {
                rows.push_str(&format!("{s} {:.9}\n", loss / T as f64));
            }
        }
        let time = start.elapsed().as_secs_f64() * 1e6 / (T * starts.len()) as f64;
        if let Some(path) = out {
            fs::write(path, rows).unwrap();
        }
        println!(
            "byte_loss {:.8} windows {} distribution_us_char {:.3}",
            total / (T * starts.len()) as f64,
            starts.len(),
            time
        );
        total / (T * starts.len()) as f64
    }

    /// Retain the full mass of every partial spelling. At a piece boundary,
    /// project the completed mass onto the most probable K token histories.
    /// This approximation depends only on bytes already consumed. There is
    /// a normalized next-byte distribution even when K=1.
    fn decode(
        &self,
        initial: &[Path],
        beam: usize,
        length: usize,
        mut predict: impl FnMut(&[u16], &mut [f64]),
        mut observe: impl FnMut(usize, &[f64; 256]) -> u8,
    ) {
        let mut active = initial.to_vec();
        let mut pending: Vec<(usize, Vec<f64>)> = Vec::new();
        let mut histories = vec![Vec::new()];
        let mut complete = Vec::new();
        for i in 0..length {
            let mut dist = [0.; 256];
            for path in &active {
                let b = self.words[usize::from(path.id)][path.offset];
                dist[usize::from(b)] += path.mass;
            }
            for (_, probs) in &pending {
                for (byte, ids) in self.by_first.iter().enumerate() {
                    dist[byte] += ids.iter().map(|&id| probs[id]).sum::<f64>();
                }
            }
            debug_assert!((dist.iter().sum::<f64>() - 1.).abs() < 1e-8);
            let byte = observe(i, &dist);
            if i + 1 == length {
                break;
            }
            let likelihood = dist[usize::from(byte)];
            assert!(likelihood > 0.);
            complete.clear();
            active.retain_mut(|path| {
                let w = &self.words[usize::from(path.id)];
                if w[path.offset] != byte {
                    return false;
                }
                path.mass /= likelihood;
                path.offset += 1;
                if path.offset == w.len() {
                    complete.push(*path);
                    false
                } else {
                    true
                }
            });
            for (parent, probs) in pending.drain(..) {
                for &id in &self.by_first[usize::from(byte)] {
                    let path = Path {
                        id: id as u16,
                        offset: 1,
                        parent,
                        mass: probs[id] / likelihood,
                    };
                    if self.words[id].len() == 1 {
                        complete.push(path)
                    } else {
                        active.push(path)
                    }
                }
            }
            if complete.is_empty() {
                continue;
            }
            let total: f64 = complete.iter().map(|p| p.mass).sum();
            if complete.len() > beam {
                complete.select_nth_unstable_by(beam, |a, b| {
                    b.mass
                        .total_cmp(&a.mass)
                        .then_with(|| a.id.cmp(&b.id))
                        .then_with(|| a.parent.cmp(&b.parent))
                });
                complete.truncate(beam);
            }
            let retained: f64 = complete.iter().map(|p| p.mass).sum();
            for p in &complete {
                let mut ctx = histories[p.parent].clone();
                if ctx.len() == T {
                    ctx.remove(0);
                }
                ctx.push(p.id);
                let mut probs = vec![0.; self.words.len()];
                predict(&ctx, &mut probs);
                let parent = histories.len();
                histories.push(ctx);
                let scale = p.mass * total / retained;
                for pr in &mut probs {
                    *pr *= scale;
                }
                pending.push((parent, probs));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Path {
    id: u16,
    offset: usize,
    parent: usize,
    mass: f64,
}

fn distribution(m: &Model, tape: &mut Tape, ids: &[u16], logits: &mut [f64]) {
    m.forward(ids, tape, 0., &mut Rng(0), &mut [0; 2 * L]);
    let mut buf = [0; 64];
    m.logits(m.readin(&tape.xs, L, ids.len() - 1, &mut buf), logits);
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for p in logits.iter_mut() {
        *p = (*p - max).exp();
    }
    let z: f64 = logits.iter().sum();
    for p in logits {
        *p /= z;
    }
}

/// The integer dot product plus bias has finitely many possible values.
/// Reuse their exponentials and the causal layers for an unchanged prefix.
struct Softmax {
    low: i32,
    exp: Vec<f64>,
    last: Vec<u16>,
}

impl Softmax {
    fn new(m: &Model) -> Self {
        let bits = (m.hw * 64) as i32;
        let low = m.hb.iter().min().unwrap() - bits;
        let high = m.hb.iter().max().unwrap() + bits;
        let scale = m.logit_scale();
        let exp = if (high - low) as f64 * scale < 680. && high - low < 100000 {
            (low..=high)
                .map(|i| ((i - high) as f64 * scale).exp())
                .collect()
        } else {
            vec![]
        };
        Self {
            low,
            exp,
            last: Vec::new(),
        }
    }
    fn predict(&mut self, m: &Model, tape: &mut Tape, ids: &[u16], out: &mut [f64]) {
        if m.tree.is_some() || self.exp.is_empty() {
            distribution(m, tape, ids, out);
            return;
        }
        let start = self
            .last
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count();
        m.forward_from(ids, tape, 0., &mut Rng(0), &mut [0; 2 * L], start);
        self.last.clear();
        self.last.extend_from_slice(ids);
        let mut scratch = [0; 64];
        let x = m.readin(&tape.xs, L, ids.len() - 1, &mut scratch);
        let mut ex = [0; 128];
        m.readout(x, &mut ex, &mut [0; 128]);
        let bits = (m.hw * 64) as i32 - self.low;
        match m.hw {
            1 => {
                for ((p, &w), &bias) in out.iter_mut().zip(&m.head.w).zip(&m.hb) {
                    *p = self.exp[(bits + bias - 2 * (ex[0] ^ w).count_ones() as i32) as usize];
                }
            }
            2 => {
                for ((p, w), &bias) in out.iter_mut().zip(m.head.w.chunks_exact(2)).zip(&m.hb) {
                    let hd = (ex[0] ^ w[0]).count_ones() + (ex[1] ^ w[1]).count_ones();
                    *p = self.exp[(bits + bias - 2 * hd as i32) as usize];
                }
            }
            _ => {
                for (id, p) in out.iter_mut().enumerate() {
                    *p = self.exp[(m.integer_logit(&ex, id) - self.low) as usize];
                }
            }
        }
        let inv = 1. / out.iter().sum::<f64>();
        for p in out {
            *p *= inv;
        }
    }
}

/// One boundary expansion per byte. All partial spellings retain their
/// probability. Keep existing paths only when they match the observed byte
/// and instantiate new paths lazily from the last vocabulary distribution.
struct OneBeam<'a> {
    initial: Vec<Vec<Path>>,
    start: [f64; 256],
    pieces: &'a Pieces,
    root: Vec<f64>,
    active: Vec<Path>,
    next: Vec<Path>,
    histories: Vec<Vec<u16>>,
}

impl<'a> OneBeam<'a> {
    fn new(pieces: &'a Pieces, initial: &[Path]) -> Self {
        let mut states = vec![Vec::new(); 256];
        let mut start = [0.; 256];
        for p in initial {
            let byte = usize::from(pieces.words[usize::from(p.id)][p.offset]);
            start[byte] += p.mass;
            states[byte].push(*p);
        }
        Self {
            initial: states,
            start,
            pieces,
            root: vec![0.; pieces.words.len()],
            active: vec![],
            next: vec![],
            histories: vec![],
        }
    }

    fn decode(
        &mut self,
        length: usize,
        mut predict: impl FnMut(&[u16], &mut [f64]),
        mut observe: impl FnMut(usize, &[f64; 256]) -> u8,
    ) {
        let mut dist = self.start;
        self.histories.clear();
        self.histories.push(Vec::new());
        self.active.clear();
        let mut root_mass = 0.;
        let mut root_parent = 0;
        for i in 0..length {
            let byte = observe(i, &dist);
            if i + 1 == length {
                break;
            }
            let inv = 1. / dist[usize::from(byte)];
            let mut next_dist = [0.; 256];
            self.next.clear();
            let mut winner = None::<Path>;
            let mut complete = 0.;
            let mut advance = |mut p: Path| {
                let word = &self.pieces.words[usize::from(p.id)];
                p.mass *= inv;
                p.offset += 1;
                if p.offset == word.len() {
                    complete += p.mass;
                    if winner.is_none_or(|w| {
                        p.mass > w.mass || (p.mass == w.mass && (p.id, p.parent) < (w.id, w.parent))
                    }) {
                        winner = Some(p);
                    }
                } else {
                    next_dist[usize::from(word[p.offset])] += p.mass;
                    self.next.push(p);
                }
            };
            if i == 0 {
                for &p in &self.initial[usize::from(byte)] {
                    advance(p);
                }
            } else {
                for &p in &self.active {
                    if self.pieces.words[usize::from(p.id)][p.offset] == byte {
                        advance(p);
                    }
                }
                if root_mass > 0. {
                    for &id in &self.pieces.by_first[usize::from(byte)] {
                        advance(Path {
                            id: id as u16,
                            offset: 0,
                            parent: root_parent,
                            mass: self.root[id] * root_mass,
                        });
                    }
                }
            }
            root_mass = complete;
            if let Some(w) = winner {
                let mut ctx = self.histories[w.parent].clone();
                if ctx.len() == T {
                    ctx.remove(0);
                }
                ctx.push(w.id);
                predict(&ctx, &mut self.root);
                root_parent = self.histories.len();
                self.histories.push(ctx);
                for (c, range) in &self.pieces.ranges {
                    let sum = self.root[range.clone()].iter().sum::<f64>();
                    next_dist[*c] += sum * root_mass;
                }
            }
            std::mem::swap(&mut self.next, &mut self.active);
            dist = next_dist;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Pieces {
        Pieces::parse(b"UNI1\x01\x00\xffa\x02\x00\xffab\x01\x00\xffb", b"ab")
    }

    #[test]
    fn compressed_dictionary_preserves_ids_scores_and_signature() {
        let dict = tiny();
        let compact = Pieces::parse(
            b"UNI2\0\x01\x00\xffa\x01\x01\x00\xffb\0\x01\x00\xffb",
            b"ab",
        );
        assert_eq!(dict.signature(), compact.signature());
        assert_eq!(compact.encode(b"aababb"), [0, 1, 1, 2]);
        let input = b"abababbbaaba";
        for temp in [0.1, 1.0, 10.0] {
            let ids = compact.sample(input, temp, &mut Rng(19));
            assert_eq!(ids, dict.sample(input, temp, &mut Rng(19)));
            assert_eq!(
                ids.iter()
                    .flat_map(|&id| compact.words[usize::from(id)].clone())
                    .collect::<Vec<_>>(),
                input
            );
        }
    }

    #[test]
    fn conditional_byte_probabilities_match_exhaustive_histories() {
        let dict = tiny();
        let initial = vec![
            Path {
                id: 0,
                offset: 0,
                parent: 0,
                mass: 0.2,
            },
            Path {
                id: 1,
                offset: 0,
                parent: 0,
                mass: 0.3,
            },
            Path {
                id: 1,
                offset: 1,
                parent: 0,
                mass: 0.3,
            },
            Path {
                id: 2,
                offset: 0,
                parent: 0,
                mass: 0.2,
            },
        ];
        let predict = |ctx: &[u16], p: &mut [f64]| {
            let x = 0.1 + 0.1 * f64::from(*ctx.last().unwrap());
            p.copy_from_slice(&[x, 0.6 - x, 0.4]);
        };
        let input = b"abababbbaa";
        let mut states = initial
            .iter()
            .map(|p| (vec![p.id], p.offset, p.mass))
            .collect::<Vec<_>>();
        let mut exact = Vec::new();
        for &byte in input {
            let mut dist = [0.; 256];
            for (ids, off, pr) in &states {
                dist[usize::from(dict.words[usize::from(*ids.last().unwrap())][*off])] += pr;
            }
            exact.push(dist);
            let mut next = vec![];
            for (ids, off, pr) in states {
                let word = &dict.words[usize::from(*ids.last().unwrap())];
                if word[off] != byte {
                    continue;
                }
                let mass = pr / dist[usize::from(byte)];
                if off + 1 == word.len() {
                    let mut probs = [0.; 3];
                    predict(&ids, &mut probs);
                    for (id, p) in probs.into_iter().enumerate() {
                        let mut path = ids.clone();
                        path.push(id as u16);
                        next.push((path, 0, mass * p));
                    }
                } else {
                    next.push((ids, off + 1, mass));
                }
            }
            states = next;
        }
        dict.decode(&initial, usize::MAX, input.len(), predict, |i, d| {
            for (a, b) in d.iter().zip(&exact[i]) {
                assert!((a - b).abs() < 1e-12);
            }
            input[i]
        });
        let mut slow = vec![];
        dict.decode(&initial, 1, input.len(), predict, |i, d| {
            slow.push(*d);
            input[i]
        });
        OneBeam::new(&dict, &initial).decode(input.len(), predict, |i, d| {
            assert!((d.iter().sum::<f64>() - 1.).abs() < 1e-12);
            for (a, b) in d.iter().zip(&slow[i]) {
                assert!((a - b).abs() < 1e-12);
            }
            input[i]
        });
    }

    #[test]
    #[should_panic]
    fn missing_singleton_is_rejected() {
        Pieces::parse(b"UNI1\x01\0\0a", b"ab");
    }
}
