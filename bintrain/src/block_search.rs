//! Verify a rotation step as a single proposal on fresh training windows.
//! Includes threshold and attention-offset changes in the same transaction.
use crate::{vloss, Model, Rng, Tape, L, T};

pub struct Search {
    windows: usize,
    rng: Rng,
    replay: Vec<u16>,
    swaps: Vec<u16>,
    pub accepted: usize,
    pub rejected: usize,
}

pub struct Proposal {
    layer: usize,
    weights: Vec<Vec<u64>>,
    ints: Vec<Vec<i32>>,
    starts: Vec<usize>,
    replay_starts: Vec<usize>,
    swaps: Vec<usize>,
    margins: Vec<[i32; 2]>,
    before: f64,
}

pub fn decode_pairs(raw: Vec<u8>, vocab: usize) -> Vec<u16> {
    assert_eq!(raw.len() % (2 * (T + 1)), 0, "incomplete pair of windows");
    assert!(raw.iter().all(|&id| usize::from(id) < vocab));
    for pair in raw.chunks_exact(2 * (T + 1)) {
        assert_ne!(pair[T], pair[2 * T + 1], "identical target and foil");
    }
    raw.into_iter().map(u16::from).collect()
}

fn retains_margins(before: &[i32; 2], after: &[i32; 2]) -> bool {
    before
        .iter()
        .zip(after)
        .all(|(old, new)| *new >= (*old).min(8))
}

impl Search {
    pub fn new(windows: usize, seed: u64, replay: Vec<u8>, swaps: Vec<u8>, vocab: usize) -> Self {
        assert!(windows > 0 && replay.len() % (T + 1) == 0);
        assert!(replay.iter().all(|&id| usize::from(id) < vocab));
        Self {
            swaps: decode_pairs(swaps, vocab),
            windows,
            rng: Rng(seed ^ 0x726f757465),
            replay: replay.into_iter().map(u16::from).collect(),
            accepted: 0,
            rejected: 0,
        }
    }

    fn loss(&self, model: &Model, tapes: &mut [Tape], train: &[u16], proposal: &Proposal) -> f64 {
        let ordinary = vloss(model, tapes, train, &proposal.starts);
        if proposal.replay_starts.is_empty() {
            return ordinary;
        }
        // Each replay record ends at a naturally repeated training target.
        // Checking that last prediction keeps its contribution independent
        // of how many uninformative positions precede it in the record.
        let mut loss = 0.;
        let mut logits = vec![0.; model.v];
        for &start in &proposal.replay_starts {
            let seq = &self.replay[start..start + T + 1];
            model.forward(seq, &mut tapes[0], 0., &mut Rng(0), &mut [0; 2 * L]);
            model.logits(
                model.readin(&tapes[0].xs, L, T - 1, &mut [0; 64]),
                &mut logits,
            );
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            loss += max - logits[usize::from(seq[T])]
                + logits.iter().map(|x| (x - max).exp()).sum::<f64>().ln();
        }
        ordinary + 0.15 * loss / proposal.replay_starts.len() as f64
    }

    // Both assignments have the same training prefix except for the earlier
    // name. Compare their correct-name logit margins before and after a step.
    fn margins(&self, model: &Model, tapes: &mut [Tape], selected: &[usize]) -> Vec<[i32; 2]> {
        selected
            .iter()
            .map(|&index| {
                let pair = &self.swaps[index * 2 * (T + 1)..][..2 * (T + 1)];
                let mut margins = [0; 2];
                for (i, seq) in pair.chunks_exact(T + 1).enumerate() {
                    model.forward(seq, &mut tapes[0], 0., &mut Rng(0), &mut [0; 2 * L]);
                    let mut scratch = [0; 64];
                    let state = model.readin(&tapes[0].xs, L, T - 1, &mut scratch);
                    margins[i] = model.integer_logit(state, usize::from(seq[T]))
                        - model.integer_logit(state, usize::from(pair[(1 - i) * (T + 1) + T]));
                }
                margins
            })
            .collect()
    }

    pub fn propose(
        &mut self,
        model: &mut Model,
        tapes: &mut [Tape],
        train: &[u16],
        layer: usize,
    ) -> Proposal {
        let first = 3 + 9 * layer;
        let mut proposal = Proposal {
            layer,
            weights: (first..first + 4)
                .map(|id| {
                    let b = model.bits(id).unwrap();
                    assert!(b.m.is_empty(), "verified rotation requires binary weights");
                    b.w.clone()
                })
                .collect(),
            ints: (first + 4..first + 9)
                .map(|id| model.ints(id).clone())
                .collect(),
            starts: (0..self.windows)
                .map(|_| self.rng.below(train.len() - T - 1))
                .collect(),
            replay_starts: if self.replay.is_empty() {
                Vec::new()
            } else {
                (0..self.windows)
                    .map(|_| self.rng.below(self.replay.len() / (T + 1)) * (T + 1))
                    .collect()
            },
            swaps: if self.swaps.is_empty() {
                Vec::new()
            } else {
                let pairs = self.swaps.len() / (2 * (T + 1));
                (0..self.windows).map(|_| self.rng.below(pairs)).collect()
            },
            margins: Vec::new(),
            before: 0.,
        };
        proposal.margins = self.margins(model, tapes, &proposal.swaps);
        proposal.before = self.loss(model, tapes, train, &proposal);
        proposal
    }

    pub fn accept(
        &mut self,
        model: &mut Model,
        tapes: &mut [Tape],
        train: &[u16],
        proposal: Proposal,
    ) -> bool {
        if self.loss(model, tapes, train, &proposal) < proposal.before
            && self
                .margins(model, tapes, &proposal.swaps)
                .iter()
                .zip(&proposal.margins)
                .all(|(new, old)| retains_margins(old, new))
        {
            self.accepted += 1;
            return true;
        }
        let first = 3 + 9 * proposal.layer;
        for (id, saved) in (first..first + 4).zip(proposal.weights) {
            let tensor = model.bits(id).unwrap();
            for (word, original) in saved.into_iter().enumerate() {
                let mut difference = tensor.w[word] ^ original;
                while difference != 0 {
                    tensor.flip(64 * word + difference.trailing_zeros() as usize);
                    difference &= difference - 1;
                }
            }
        }
        for (id, saved) in (first + 4..first + 9).zip(proposal.ints) {
            *model.ints(id) = saved;
        }
        self.rejected += 1;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn either_assignment_can_veto_a_proposal() {
        assert!(!retains_margins(&[12, 1], &[12, -1]));
        assert!(!retains_margins(&[-2, 5], &[-3, 9]));
        assert!(retains_margins(&[12, -3], &[8, 0]));
    }

    #[test]
    #[should_panic(expected = "identical target and foil")]
    fn paired_supervision_needs_distinct_targets() {
        decode_pairs(vec![0; 2 * (T + 1)], 8);
    }
}
