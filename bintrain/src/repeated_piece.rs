//! Counterfactual next-piece supervision using repetitions in training prose.
//! Given a repeated word, swap its identity consistently in the prefix and
//! compare its continuation with an absent word of similar corpus frequency.
use crate::{prose_codec::Codec, Rng, T};

pub struct Repetitions {
    ends: Vec<usize>,
    bins: Vec<Vec<u16>>,
    groups: Vec<Option<usize>>,
}

impl Repetitions {
    pub fn new(train: &[u16], codec: &Codec) -> Self {
        let words = codec.pieces();
        let mut counts = vec![0u32; words.len()];
        for &id in train {
            counts[usize::from(id)] += 1;
        }
        let mut bins = vec![Vec::new(); 64];
        let mut groups = vec![None; words.len()];
        for (id, word) in words.iter().enumerate() {
            if word.len() >= 3
                && word[0] == b' '
                && word[1..].iter().all(u8::is_ascii_alphabetic)
                && counts[id] >= 16
            {
                let group =
                    counts[id].ilog2() as usize + 32 * usize::from(word[1].is_ascii_uppercase());
                groups[id] = Some(group);
                bins[group].push(id as u16);
            }
        }
        let mut ends = Vec::new();
        for end in (T..train.len() - 1).step_by(3) {
            let id = train[end];
            let is_word_end = |next: u16| !words[usize::from(next)][0].is_ascii_alphabetic();
            if groups[usize::from(id)].is_some_and(|g| bins[g].len() >= 4)
                && is_word_end(train[end + 1])
                && (end - T..end - 2).any(|j| train[j] == id && is_word_end(train[j + 1]))
            {
                ends.push(end);
            }
        }
        assert!(
            !ends.is_empty(),
            "no training windows with repeated whole pieces"
        );
        Self { ends, bins, groups }
    }

    pub fn example(&self, train: &[u16], seed: usize) -> ([u16; T + 1], u16) {
        let mut rng = Rng(seed as u64);
        loop {
            let end = self.ends[rng.below(self.ends.len())];
            let mut seq: [u16; T + 1] = train[end - T..=end].try_into().unwrap();
            let actual = seq[T];
            let candidates = &self.bins[self.groups[usize::from(actual)].unwrap()];
            let foil = candidates[rng.below(candidates.len())];
            if seq.contains(&foil) {
                continue;
            }
            if rng.next() & 1 == 0 {
                return (seq, foil);
            }
            for token in &mut seq {
                if *token == actual {
                    *token = foil;
                }
            }
            return (seq, actual);
        }
    }
}
