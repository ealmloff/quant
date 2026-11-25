//! Inference weights. Integer thresholds/biases and optional masks follow the
//! packed matrices in the same tensor order used by the trainer.
use crate::{Model, DR, H, L, LSC, MH, T};
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;

impl Model {
    fn tensor_count(&self) -> usize {
        3 + 9 * L + 2 * usize::from(self.fin.is_some())
    }

    fn header(&self, vocabulary: &[u8]) -> Vec<u8> {
        let attention = if self.attention_fallback {
            " best-key"
        } else {
            ""
        };
        format!(
            "BGATES1\n{} {L} {H} {MH} {T} {} {} {} {} {} {:?} {:?}{attention}\n",
            self.d,
            self.rule as u8,
            self.hw,
            DR.load(Relaxed),
            LSC.load(Relaxed),
            self.layers.first().map_or(0, |layer| layer.qkv.b.wi),
            self.embedding,
            vocabulary
        )
        .into_bytes()
    }

    pub fn save_weights(&mut self, path: &Path, vocabulary: &[u8]) -> io::Result<()> {
        let mut data = self.header(vocabulary);
        for id in 0..self.tensor_count() {
            if let Some(t) = self.bits(id) {
                data.extend_from_slice(&(t.m.len() as u64).to_le_bytes());
                for value in t.w.iter().chain(&t.m) {
                    data.extend_from_slice(&value.to_le_bytes());
                }
            } else {
                for value in self.ints(id) {
                    data.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temporary, data)?;
        fs::rename(temporary, path)
    }

    pub fn load_weights(&mut self, path: &Path, vocabulary: &[u8]) -> io::Result<()> {
        let data = fs::read(path)?;
        let header = self.header(vocabulary);
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "weights and model configuration differ",
            )
        };
        let mut data = data.strip_prefix(header.as_slice()).ok_or_else(invalid)?;
        for id in 0..self.tensor_count() {
            if let Some(t) = self.bits(id) {
                if u64::from_le_bytes(read_number(&mut data)?) != t.m.len() as u64 {
                    return Err(invalid());
                }
                for value in t.w.iter_mut().chain(&mut t.m) {
                    *value = u64::from_le_bytes(read_number(&mut data)?);
                }
                t.nz.fill(0);
                for (i, sign) in t.s.iter_mut().enumerate() {
                    let active = t.m.is_empty() || crate::bit(&t.m, i);
                    *sign = if !active {
                        0
                    } else if crate::bit(&t.w, i) {
                        1
                    } else {
                        -1
                    };
                    if !t.nz.is_empty() {
                        t.nz[i / (64 * t.wi)] += i32::from(active);
                    }
                }
            } else {
                for value in self.ints(id) {
                    *value = i32::from_le_bytes(read_number(&mut data)?);
                }
            }
        }
        if data.is_empty() {
            Ok(())
        } else {
            Err(invalid())
        }
    }
}

fn read_number<const N: usize>(data: &mut &[u8]) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    data.read_exact(&mut bytes)?;
    Ok(bytes)
}
