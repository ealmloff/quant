//! Training-only prefix-state supervision. Each record contains a complete
//! student window followed by one packed target stream per transformer block.
use crate::{bit, Model, L, T};

pub struct Windows {
    tokens: Vec<u16>,
    targets: Vec<u64>,
    words: usize,
    strength: i32,
}

impl Windows {
    pub fn load(path: &str, model: &Model, signature: u64, strength: i32) -> Self {
        let data = std::fs::read(path).expect("read teacher targets");
        let u32_at = |i| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!(&data[..4], b"BDT1");
        assert_eq!(
            u64::from_le_bytes(data[4..12].try_into().unwrap()),
            signature
        );
        assert_eq!((u32_at(12), u32_at(16), u32_at(20)), (model.d, L, T));
        let count = u32_at(24);
        let words = L * T * model.w;
        let bytes = 2 * (T + 1) + 8 * words;
        assert_eq!(data.len(), 28 + count * bytes);
        assert!(count > 0 && (0..=4096).contains(&strength));
        let mut tokens = Vec::with_capacity(count * (T + 1));
        let mut targets = Vec::with_capacity(count * words);
        for row in data[28..].chunks_exact(bytes) {
            let (ids, signs) = row.split_at(2 * (T + 1));
            tokens.extend(
                ids.chunks_exact(2)
                    .map(|b| u16::from_le_bytes(b.try_into().unwrap())),
            );
            targets.extend(
                signs
                    .chunks_exact(8)
                    .map(|b| u64::from_le_bytes(b.try_into().unwrap())),
            );
        }
        assert!(tokens.iter().all(|&t| usize::from(t) < model.v));
        Self {
            tokens,
            targets,
            words,
            strength,
        }
    }

    pub fn window(&self, index: usize) -> (&[u16], &[u64], i32) {
        let i = index % (self.tokens.len() / (T + 1));
        (
            &self.tokens[i * (T + 1)..(i + 1) * (T + 1)],
            &self.targets[i * self.words..(i + 1) * self.words],
            self.strength,
        )
    }
}

// The derivative of -a*y*x for a signed hidden bit is -a*y. Applying it
// only on a mismatch stops already-correct teacher bits receiving votes.
pub fn guide(actual: &[u64], target: &[u64], g: &mut [i32], strength: i32) {
    for (i, grad) in g.iter_mut().enumerate() {
        if bit(actual, i) != bit(target, i) {
            *grad += if bit(target, i) { -strength } else { strength };
        }
    }
}

pub fn initialize(model: &mut Model, path: &str, signature: u64) {
    let data = std::fs::read(path).expect("read teacher embedding initialization");
    assert_eq!(&data[..4], b"BDI1");
    assert_eq!(
        u64::from_le_bytes(data[4..12].try_into().unwrap()),
        signature
    );
    assert_eq!(
        u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize,
        model.v
    );
    assert_eq!(
        u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize,
        model.d
    );
    let bytes = model.v * model.d / 8;
    assert_eq!(data.len(), 20 + 2 * bytes);
    for (matrix, raw) in [&mut model.emb, &mut model.head]
        .into_iter()
        .zip(data[20..].chunks_exact(bytes))
    {
        assert_eq!(matrix.s.len(), bytes * 8);
        for i in 0..matrix.s.len() {
            if (matrix.s[i] > 0) != (raw[i / 8] & (1 << (i % 8)) != 0) {
                matrix.flip(i);
            }
        }
    }
}
