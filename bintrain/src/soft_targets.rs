//! Low-variance gradients for a small binary training batch. Interpolate
//! the observed next symbol with a wider context teacher fitted on training
//! text. The teacher has no inference parameters and is never used for scoring.
use crate::context_vocab::ContextVocab;

pub struct Teacher {
    pub contexts: ContextVocab,
    pub(crate) mass: i16,
    pub(crate) pseudo_counts: Vec<i16>,
    vocab: usize,
}

impl Teacher {
    pub fn load(path: &str, contexts: ContextVocab, vocab: usize, fraction: f64) -> Self {
        let raw = std::fs::read(path).expect("read soft targets");
        assert!(fraction.is_finite() && (0.0..=1.0).contains(&fraction));
        assert_eq!(&raw[..4], b"TGT1");
        assert_eq!(
            u64::from_le_bytes(raw[4..12].try_into().unwrap()),
            contexts.signature
        );
        assert_eq!(
            u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize,
            contexts.len()
        );
        assert_eq!(
            u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize,
            vocab
        );
        assert_eq!(raw.len(), 20 + 4 * vocab * contexts.len());
        let mass = (fraction * 1024.).round() as i16;
        let mut pseudo_counts = Vec::with_capacity(vocab * contexts.len());
        // Quantize consecutive CDF differences so pseudo-counts sum to mass.
        for row in raw[20..].chunks_exact(4 * vocab) {
            let mut total = 0.;
            let mut previous = 0;
            for word in row.chunks_exact(4) {
                let q = f32::from_le_bytes(word.try_into().unwrap());
                assert!(q.is_finite() && q >= 0.);
                total += f64::from(q);
                let next = (total * f64::from(mass)).round() as i16;
                pseudo_counts.push(next - previous);
                previous = next;
            }
            assert_eq!(previous, mass);
        }
        Self {
            contexts,
            mass,
            pseudo_counts,
            vocab,
        }
    }

    pub fn smooth(&self, row: usize, observed: usize, errors: &mut [i16]) {
        assert_eq!(errors.len(), self.vocab);
        errors[observed] += self.mass;
        for (g, &count) in errors
            .iter_mut()
            .zip(&self.pseudo_counts[row * self.vocab..])
        {
            *g -= count;
        }
    }
}
