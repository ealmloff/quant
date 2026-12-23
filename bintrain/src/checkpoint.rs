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
        self.header_for_t(vocabulary, T)
    }

    fn header_for_t(&self, vocabulary: &[u8], t_len: usize) -> Vec<u8> {
        let attention = if self.attention_fallback {
            " best-key"
        } else {
            ""
        };
        format!(
            "BGATES1\n{} {L} {H} {MH} {t_len} {} {} {} {} {} {:?} {:?}{attention}\n",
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

    pub fn write_weights(
        &mut self,
        path: &Path,
        vocabulary: &[u8],
        compact: bool,
        seed: u64,
        mixed: bool,
        seed_layers: Option<&[usize]>,
    ) -> io::Result<()> {
        let mut layer_seeds = None;
        if let Some(map) = seed_layers {
            if !compact
                || !mixed
                || self.context_vocab.is_none()
                || map.len() != L
                || map.iter().any(|&i| i >= L)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "seedlayers requires compact mixed storage and one valid source for each block",
                ));
            }
            let mut state = seed;
            let starts: Vec<u64> = self
                .layers
                .iter()
                .map(|layer| {
                    let start = state;
                    let words: usize = [&layer.ao, &layer.m2, &layer.qkv, &layer.m1]
                        .iter()
                        .map(|matrix| matrix.b.w.len())
                        .sum();
                    state = state.wrapping_add(crate::SPLITMIX_STEP.wrapping_mul(words as u64));
                    start
                })
                .collect();
            layer_seeds = Some(map.iter().map(|&i| starts[i]).collect::<Vec<_>>());
        }
        let mut data = self.header(vocabulary);
        let offset = data.len() + 8;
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
        if compact && self.context_vocab.is_none() {
            let mut wrapper = b"BGZ1".to_vec();
            wrapper.extend(zstd::bulk::compress(&data, 12)?);
            data = wrapper;
        } else if compact {
            let mut masks = mixed.then(|| vec![0; self.body_tile_count().div_ceil(8)]);
            self.xor_initial_body(
                &mut data,
                offset - 8,
                seed,
                layer_seeds.as_deref(),
                masks.as_deref_mut(),
                true,
                T,
            )?;
            let dict = self
                .context_vocab
                .as_ref()
                .expect("compact requires contexts");
            assert!(
                dict.classes.iter().copied().eq(0..dict.parents.len()) && self.emb.m.is_empty()
            );
            let ordinal = self.unary_groups.as_ref().and_then(|group| {
                crate::ordinal_codec::encode(&data, offset, &dict.parents, group, self.v).ok()
            });
            data = match ordinal {
                Some(bytes) => bytes,
                None => crate::context_codec::encode(data, offset, &dict.parents, self.w * 8)?,
            };
            let mut wrapper = if let Some(starts) = layer_seeds {
                let mut wrapper = b"BLX1".to_vec();
                wrapper.extend(
                    u32::try_from(starts.len())
                        .map_err(|_| io::ErrorKind::InvalidInput)?
                        .to_le_bytes(),
                );
                for state in starts {
                    wrapper.extend(state.to_le_bytes());
                }
                wrapper
            } else {
                let mut wrapper = if mixed { b"BMX1" } else { b"BSZ1" }.to_vec();
                wrapper.extend(seed.to_le_bytes());
                wrapper
            };
            if let Some(bits) = masks {
                let size = u32::try_from(bits.len()).map_err(|_| io::ErrorKind::InvalidInput)?;
                wrapper.extend(size.to_le_bytes());
                wrapper.extend(bits);
            }
            wrapper.extend(data);
            data = wrapper;
        }
        let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temporary, data)?;
        fs::rename(temporary, path)
    }

    fn body_tile_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|ly| [&ly.qkv, &ly.ao, &ly.m1, &ly.m2])
            .map(|lin| lin.b.w.len().div_ceil(2048))
            .sum()
    }

    // Lin matrices are originally drawn in this order from one SplitMix64
    // stream. The serialized seed makes unflipped body weights reproducible.
    fn xor_initial_body(
        &self,
        data: &mut [u8],
        header: usize,
        seed: u64,
        layer_seeds: Option<&[u64]>,
        mut masks: Option<&mut [u8]>,
        encode: bool,
        file_t: usize,
    ) -> io::Result<()> {
        let mut rng = crate::Rng(seed);
        let mut tile = 0;
        let mut offset = header + 16 + 8 * (self.emb.w.len() + self.head.w.len()) + 4 * self.v;
        for (layer, ly) in self.layers.iter().enumerate() {
            if let Some(states) = layer_seeds {
                rng = crate::Rng(states[layer]);
            }
            let mats = [&ly.qkv, &ly.ao, &ly.m1, &ly.m2];
            let mut starts = [0; 4];
            for (i, m) in mats.iter().enumerate() {
                if !m.b.m.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "seeded storage requires binary weights",
                    ));
                }
                starts[i] = offset + 8;
                offset = starts[i] + m.b.w.len() * 8;
            }
            for i in [1, 3, 0, 2] {
                let len = mats[i].b.w.len() * 8;
                let slice = data
                    .get_mut(starts[i]..starts[i] + len)
                    .ok_or(io::ErrorKind::UnexpectedEof)?;
                for bytes in slice.chunks_mut(2048 * 8) {
                    let bit = 1 << (tile % 8);
                    let literal = !encode && masks.as_ref().is_some_and(|m| m[tile / 8] & bit != 0);
                    let original = (encode && masks.is_some()).then(|| bytes.to_vec());
                    for word in bytes.chunks_exact_mut(8) {
                        let random = rng.next().to_le_bytes();
                        if !literal {
                            for (value, mask) in word.iter_mut().zip(random) {
                                *value ^= mask;
                            }
                        }
                    }
                    // Structured signs can compress better directly than as deltas
                    // from a random matrix. Both representations decode losslessly.
                    if let (Some(raw), Some(m)) = (original, masks.as_deref_mut()) {
                        if zstd::bulk::compress(&raw, 1)?.len()
                            < zstd::bulk::compress(bytes, 1)?.len()
                        {
                            bytes.copy_from_slice(&raw);
                            m[tile / 8] |= bit;
                        }
                    }
                    tile += 1;
                }
            }
            offset += 4 * (H + H * file_t + mats.iter().map(|m| m.th.len()).sum::<usize>());
        }
        Ok(())
    }
    pub fn load_weights(&mut self, path: &Path, vocabulary: &[u8]) -> io::Result<()> {
        let data = fs::read(path)?;
        let layer_seeded = data.starts_with(b"BLX1");
        let mixed = data.starts_with(b"BMX1") || layer_seeded;
        let mut layer_seeds = None;
        let mut masks = None;
        let (data, seed) = if mixed || data.starts_with(b"BSZ1") {
            let mut bytes = &data[4..];
            let seed = if layer_seeded {
                if u32::from_le_bytes(read_number(&mut bytes)?) as usize != L {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                let states = (0..L)
                    .map(|_| Ok(u64::from_le_bytes(read_number(&mut bytes)?)))
                    .collect::<io::Result<Vec<_>>>()?;
                layer_seeds = Some(states);
                0
            } else {
                u64::from_le_bytes(read_number(&mut bytes)?)
            };
            if mixed {
                let size = u32::from_le_bytes(read_number(&mut bytes)?) as usize;
                if size != self.body_tile_count().div_ceil(8) {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                let (raw, rest) = bytes
                    .split_at_checked(size)
                    .ok_or(io::ErrorKind::UnexpectedEof)?;
                masks = Some(raw.to_vec());
                bytes = rest;
            }
            if !(bytes.starts_with(b"BCZ1") || bytes.starts_with(b"BOZ1")) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid seeded checkpoint",
                ));
            }
            (bytes.to_vec(), Some(seed))
        } else {
            (data, None)
        };
        let mut file_t = T;
        let mut header = self.header(vocabulary);
        let header32 = self.header_for_t(vocabulary, 32);
        // Support warm-starting a longer-context model (e.g. T=128) from a T=32 checkpoint.
        let mut try_decode = |hdr: &[u8], ft: usize| -> io::Result<Vec<u8>> {
            if [b"BCZ1", b"BOZ1", b"BGZ1"]
                .iter()
                .any(|tag| data.starts_with(*tag))
            {
                let mut size = hdr.len();
                for id in 0..self.tensor_count() {
                    size += if let Some(t) = self.bits(id) {
                        8 + 8 * (t.w.len() + t.m.len())
                    } else if id >= 3 && id < 3 + 9 * L && (id - 3) % 9 == 8 {
                        4 * (H + H * ft)
                    } else {
                        4 * self.ints(id).len()
                    };
                }
                if data.starts_with(b"BGZ1") {
                    zstd::bulk::decompress(&data[4..], size)
                } else {
                    let dict = self.context_vocab.as_ref().ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "context vocabulary required")
                    })?;
                    if data.starts_with(b"BOZ1") {
                        crate::ordinal_codec::decode(
                            &data,
                            hdr,
                            &dict.parents,
                            self.w * 8,
                            self.v,
                            size,
                        )
                    } else {
                        crate::context_codec::decode(data.clone(), hdr, &dict.parents, self.w * 8, size)
                    }
                }
            } else {
                Ok(data.clone())
            }
        };
        let mut data = match try_decode(&header, T) {
            Ok(d) if d.starts_with(&header) => d,
            _ if T > 32 => {
                file_t = 32;
                header = header32;
                try_decode(&header, 32)?
            }
            Err(e) => return Err(e),
            Ok(d) => d,
        };
        if let Some(seed) = seed {
            self.xor_initial_body(
                &mut data,
                header.len(),
                seed,
                layer_seeds.as_deref(),
                masks.as_deref_mut(),
                false,
                file_t,
            )?;
        }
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
            } else if file_t != T && id >= 3 && id < 3 + 9 * L && (id - 3) % 9 == 8 {
                let att = self.ints(id);
                for h in 0..H {
                    att[h] = i32::from_le_bytes(read_number(&mut data)?);
                }
                for h in 0..H {
                    let mut last = 0i32;
                    for d_i in 0..file_t {
                        last = i32::from_le_bytes(read_number(&mut data)?);
                        if d_i < T {
                            att[H + h * T + d_i] = last;
                        }
                    }
                    for d_i in file_t..T {
                        att[H + h * T + d_i] = last;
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
