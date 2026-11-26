//! A byte-complete longest-match tokenizer. Frequent pieces take one symbol,
//! the remaining pieces use a fixed two-symbol prefix code.
pub struct Codec {
    pub symbols: usize,
    pub short: usize,
    pub signature: u64,
    pieces: Vec<Vec<u8>>,
    next: Vec<[u32; 256]>,
    terminal: Vec<Option<usize>>,
}

impl Codec {
    pub fn load(path: &str) -> Self {
        let raw = std::fs::read(path).expect("read piece codebook");
        assert!(raw.starts_with(b"PCD1") && raw.len() >= 6);
        let (symbols, short) = (raw[4] as usize, raw[5] as usize);
        assert!(short > 0 && short < symbols);
        let mut codec = Self {
            symbols,
            short,
            signature: raw.iter().fold(0xcbf29ce484222325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            }),
            pieces: Vec::new(),
            next: vec![[0; 256]],
            terminal: vec![None],
        };
        let mut rest = &raw[6..];
        while let Some((&len, tail)) = rest.split_first() {
            assert!(len > 0 && tail.len() >= usize::from(len));
            let (word, remaining) = tail.split_at(len.into());
            let mut node = 0;
            for &byte in word {
                let edge = codec.next[node][usize::from(byte)];
                if edge == 0 {
                    let child = codec.next.len();
                    codec.next[node][usize::from(byte)] = u32::try_from(child).unwrap();
                    codec.next.push([0; 256]);
                    codec.terminal.push(None);
                    node = child;
                } else {
                    node = edge as usize;
                }
            }
            assert!(codec.terminal[node].replace(codec.pieces.len()).is_none());
            codec.pieces.push(word.to_vec());
            rest = remaining;
        }
        assert_eq!(codec.pieces.len(), short + (symbols - short) * symbols);
        assert!(codec.next[0]
            .iter()
            .all(|&n| n != 0 && codec.terminal[n as usize].is_some()));
        codec
    }

    pub fn pieces(&self) -> &[Vec<u8>] {
        &self.pieces
    }

    pub fn encode_pieces(&self, mut bytes: &[u8]) -> Vec<u16> {
        let mut out = Vec::new();
        while !bytes.is_empty() {
            let (mut node, mut best) = (0, None);
            for (i, &byte) in bytes.iter().enumerate() {
                node = self.next[node][usize::from(byte)] as usize;
                if node == 0 {
                    break;
                }
                if let Some(id) = self.terminal[node] {
                    best = Some((id, i + 1));
                }
            }
            let (id, len) = best.expect("missing single-byte piece");
            out.push(u16::try_from(id).unwrap());
            bytes = &bytes[len..];
        }
        out
    }

    pub fn encode(&self, bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for id in self.encode_pieces(bytes).into_iter().map(usize::from) {
            if id < self.short {
                out.push(id as u8);
            } else {
                let i = id - self.short;
                out.push((self.short + i / self.symbols) as u8);
                out.push((i % self.symbols) as u8);
            }
        }
        out
    }

    pub fn decode_symbol(&self, prefix: &mut Option<usize>, symbol: usize) -> &[u8] {
        assert!(symbol < self.symbols);
        if let Some(high) = prefix.take() {
            &self.pieces[self.short + high * self.symbols + symbol]
        } else if symbol < self.short {
            &self.pieces[symbol]
        } else {
            *prefix = Some(symbol - self.short);
            &[]
        }
    }
}
