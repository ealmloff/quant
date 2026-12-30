//! Direct lexical input to the vocabulary head. Each context has 16 binary
//! features per output symbol. The final integer accumulator reads these
//! features alongside the learned transformer stream, before the sole softmax.
use crate::context_vocab::ContextVocab;

pub struct Skip {
    dict: ContextVocab,
    features: Vec<u16>,
    v: usize,
    gain: i32,
}

impl Skip {
    pub fn load(path: &str, dict: ContextVocab, codec: u64, scale: f64, v: usize) -> Self {
        let size = 32 + dict.len() * v * 2;
        let compressed = std::fs::read(path).expect("read lexical input bank");
        let raw = zstd::bulk::decompress(&compressed, size).unwrap();
        assert_eq!(raw.len(), size);
        assert_eq!(&raw[..4], b"LEX1");
        assert_eq!(
            u64::from_le_bytes(raw[4..12].try_into().unwrap()),
            dict.signature
        );
        assert_eq!(u64::from_le_bytes(raw[12..20].try_into().unwrap()), codec);
        assert_eq!(
            u64::from_le_bytes(raw[20..28].try_into().unwrap()),
            scale.to_bits()
        );
        let gain = i32::from_le_bytes(raw[28..32].try_into().unwrap());
        assert!((1..=256).contains(&gain));
        let features = raw[32..]
            .chunks_exact(2)
            .map(|w| u16::from_le_bytes(w.try_into().unwrap()))
            .collect();
        Self {
            dict,
            features,
            v,
            gain,
        }
    }
    pub fn project(&self, tokens: &[u16], pos: usize, logits: &mut [i32]) {
        let row = self.dict.row(tokens, pos) * self.v;
        for (out, &features) in logits.iter_mut().zip(&self.features[row..row + self.v]) {
            *out = (2 * features.count_ones() as i32 - 16) * self.gain;
        }
    }
    pub fn fit(
        path: &str,
        targets: &str,
        dict: &ContextVocab,
        codec: u64,
        scale: f64,
        v: usize,
        gain: i32,
    ) {
        assert!((1..=256).contains(&gain) && scale > 0.);
        let data = std::fs::read(targets).unwrap();
        assert_eq!(&data[..4], b"TGT1");
        assert_eq!(
            u64::from_le_bytes(data[4..12].try_into().unwrap()),
            dict.signature
        );
        assert_eq!(
            u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize,
            dict.len()
        );
        assert_eq!(
            u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize,
            v
        );
        assert_eq!(data.len(), 20 + 4 * dict.len() * v);
        let step = 2. * f64::from(gain) * scale;
        let mut raw = b"LEX1".to_vec();
        raw.extend(dict.signature.to_le_bytes());
        raw.extend(codec.to_le_bytes());
        raw.extend(scale.to_bits().to_le_bytes());
        raw.extend(gain.to_le_bytes());
        let mut best = vec![0; v];
        let mut levels = vec![0; v];
        for row in data[20..].chunks_exact(v * 4) {
            let q: Vec<_> = row
                .chunks_exact(4)
                .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
                .collect();
            assert!(q.iter().all(|&x| x > 0.) && (q.iter().sum::<f64>() - 1.).abs() < 1e-4);
            let log: Vec<_> = q.iter().map(|x| x.ln()).collect();
            let peak = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut best_loss = f64::INFINITY;
            for k in -8..=24 {
                let offset = 16. - peak / step + f64::from(k) / 16.;
                let (mut z, mut expected) = (0., 0.);
                for (j, level) in levels.iter_mut().enumerate() {
                    *level = (log[j] / step + offset).round().clamp(0., 16.) as u32;
                    let score = step * f64::from(*level);
                    z += score.exp();
                    expected += q[j] * score;
                }
                let loss = z.ln() - expected;
                if loss < best_loss {
                    best_loss = loss;
                    best.copy_from_slice(&levels);
                }
            }
            for &n in &best {
                raw.extend(u16::MAX.checked_shr(16 - n).unwrap_or(0).to_le_bytes());
            }
        }
        std::fs::write(path, zstd::bulk::compress(&raw, 15).unwrap()).unwrap();
    }
}
