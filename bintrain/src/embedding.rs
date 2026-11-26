/// Word addresses for a causal binary embedding. Optional n-gram banks use
/// the last words of the stream and are trained by the same bit-flip votes.
#[derive(Debug)]
pub struct Layout {
    pub lags: Vec<usize>,
    vocabulary: usize,
    pub(super) max_order: usize,
    buckets: usize,
    bank_words: usize,
}

impl Layout {
    pub fn new(words: usize, vocabulary: usize, max_order: usize, buckets: usize) -> Self {
        let bank_words = (words / 8).max(1);
        assert!((1..=crate::T).contains(&max_order) && (max_order - 1) * bank_words < words);
        assert!(max_order == 1 || buckets > 0);
        Self {
            lags: vec![0; words],
            vocabulary,
            max_order,
            buckets,
            bank_words,
        }
    }

    fn character_words(&self) -> usize {
        self.lags.len() - (self.max_order - 1) * self.bank_words
    }

    pub fn storage_rows(&self) -> usize {
        (self.vocabulary * self.character_words()
            + self.buckets * (self.max_order - 1) * self.bank_words)
            .div_ceil(self.lags.len())
    }

    pub fn address(&self, tokens: &[u16], position: usize, word: usize) -> usize {
        let character_words = self.character_words();
        if word < character_words {
            return tokens[position.saturating_sub(self.lags[word])] as usize * character_words
                + word;
        }
        let bank = (word - character_words) / self.bank_words;
        let mut key = 0usize;
        for offset in (0..bank + 2).rev() {
            let symbol = position
                .checked_sub(offset)
                .map_or(0, |p| 1 + tokens[p] as usize);
            key = key.wrapping_mul(self.vocabulary + 1).wrapping_add(symbol);
        }
        self.vocabulary * character_words
            + (bank * self.buckets + key % self.buckets) * self.bank_words
            + (word - character_words) % self.bank_words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_causal_disjoint_and_in_bounds() {
        let mut layout = Layout::new(8, 65, 4, 257);
        layout.lags[..4].copy_from_slice(&[0, 1, 2, 3]);
        let tokens = [1, 2, 3, 4, 5];
        for p in 0..tokens.len() {
            for w in 0..8 {
                let address = layout.address(&tokens, p, w);
                assert_eq!(address, layout.address(&tokens[..=p], p, w));
                assert!(address < 8 * layout.storage_rows());
                if w < 5 {
                    assert_eq!(
                        address,
                        tokens[p.saturating_sub(layout.lags[w])] as usize * 5 + w
                    );
                } else {
                    assert_eq!((address - 65 * 5) / 257, w - 5);
                }
            }
        }
    }
}
