//! Overlapping input vocabulary. Each position uses the longest stored byte
//! string ending there. The output vocabulary is always the individual bytes.
use std::collections::HashMap;
use std::fs;
pub struct ContextVocab {
    ids: HashMap<u64, usize>,
    pub classes: Vec<usize>,
    pub parents: Vec<usize>,
    pub signature: u64,
}

impl ContextVocab {
    pub fn load(path: &str, alphabet: &[u8]) -> Self {
        let data = fs::read(path).expect("read input vocabulary");
        assert!(data.starts_with(b"CTX1") && data[4] as usize == alphabet.len());
        assert_eq!(&data[5..5 + alphabet.len()], alphabet);
        let mut prev = Vec::new();
        let mut keys: Vec<u64> = (1..=alphabet.len() as u64).collect();
        let mut rest = &data[5 + alphabet.len()..];
        while let Some((&length, tail)) = rest.split_first() {
            let prefix = (length >> 4) as usize;
            let suffix = (length & 15) as usize;
            assert!(prefix <= prev.len() && suffix != 0 && (2..=8).contains(&(prefix + suffix)));
            let (added, remaining) = tail.split_at(suffix);
            assert!(added
                .iter()
                .all(|&id| id > 0 && id as usize <= alphabet.len()));
            prev.truncate(prefix);
            prev.extend_from_slice(added);
            let mut bytes = [0; 8];
            bytes[..prev.len()].copy_from_slice(&prev);
            keys.push(u64::from_le_bytes(bytes));
            rest = remaining;
        }
        let ids: HashMap<_, _> = keys.iter().copied().zip(0..keys.len()).collect();
        assert_eq!(ids.len(), keys.len());
        let parents = keys
            .iter()
            .map(|&key| {
                let mut k = key;
                while k > 255 {
                    let high = (63 - k.leading_zeros()) / 8 * 8;
                    k &= (1u64 << high) - 1;
                    if let Some(&parent) = ids.get(&k) {
                        return parent;
                    }
                }
                ids[&k]
            })
            .collect();
        let signature = data.iter().fold(0xcbf29ce484222325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        Self {
            classes: (0..ids.len()).collect(),
            ids,
            parents,
            signature,
        }
    }
    pub fn row(&self, tokens: &[u16], position: usize) -> usize {
        let mut row = tokens[position] as usize;
        let mut key = (row + 1) as u64;
        for lag in 1..=position.min(7) {
            key |= (u64::from(tokens[position - lag]) + 1) << (8 * lag);
            if let Some(&matched) = self.ids.get(&key) {
                row = matched
            }
        }
        row
    }
    pub fn assign(&mut self, path: &str) {
        let data = fs::read(path).expect("read context classes");
        assert_eq!(data.len(), 2 * self.ids.len());
        self.classes = data
            .chunks_exact(2)
            .map(|two| usize::from(u16::from_le_bytes([two[0], two[1]])))
            .collect();
        self.signature = data.iter().fold(self.signature, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
    }
    pub fn len(&self) -> usize {
        self.classes.iter().max().unwrap() + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suffixes_can_skip_an_unlisted_parent() {
        let root = std::env::temp_dir().join(format!("ctx-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("vocab");
        // Keys are most-recent byte first. The first entry is "ba";
        // the second is "bbba", without a three-byte context in the file.
        fs::write(&path, b"CTX1\x02ab\x02\x01\x02\x22\x02\x02").unwrap();
        let mut v = ContextVocab::load(path.to_str().unwrap(), b"ab");
        assert_eq!(v.row(&[1, 1, 1, 0], 3), 3);
        assert_eq!(v.row(&[1, 1, 0], 2), 2);
        assert_eq!(v.row(&[0, 0], 1), 0);
        assert_eq!(v.parents, [0, 1, 0, 2]);
        let signature = v.signature;
        assert_eq!(
            signature,
            ContextVocab::load(path.to_str().unwrap(), b"ab").signature
        );
        let map = root.join("map");
        fs::write(&map, [0, 0, 1, 0, 1, 0, 0, 0]).unwrap();
        v.assign(map.to_str().unwrap());
        assert_eq!(v.len(), 2);
        assert_eq!(v.classes[v.row(&[1, 1, 1, 0], 3)], 0);
        assert_ne!(signature, v.signature);
        fs::remove_dir_all(root).unwrap();
    }
}
