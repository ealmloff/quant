//! Lossless encoding for binary columns with a common output symbol. Store
//! each consecutive run of ones by its length, delta coded against a suffix.
//! The packed sign matrices are reconstructed exactly on checkpoint load.
use std::io;
const MAGIC: &[u8] = b"BOZ1";
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid binary run lengths")
}

fn predictor(level: &[u8], base: &[u8], limits: &[u8]) -> i8 {
    (-12i8..=12)
        .min_by_key(|&shift| {
            let changed = level
                .iter()
                .zip(base)
                .zip(limits)
                .filter(|((x, b), k)| **x != adjust(**b, shift, **k))
                .count();
            (changed, shift.unsigned_abs())
        })
        .unwrap()
}
fn adjust(value: u8, shift: i8, limit: u8) -> u8 {
    (i16::from(value) + i16::from(shift)).clamp(0, i16::from(limit)) as u8
}

pub fn encode(
    data: &[u8],
    offset: usize,
    parents: &[usize],
    group: &[u8],
    v: usize,
) -> io::Result<Vec<u8>> {
    let n = parents.len();
    let d = group.len();
    let w = d / 8;
    let mut limits = vec![0u8; v];
    for &j in group {
        let l = limits.get_mut(usize::from(j)).ok_or_else(invalid)?;
        *l = l.checked_add(1).ok_or_else(invalid)?;
    }
    let mut levels = vec![0; n * v];
    let mut shifts = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    let (mut ids, mut values) = (vec![], vec![]);
    for (i, &p) in parents.iter().enumerate() {
        let mut ended = vec![false; v];
        let mut cur = vec![0u8; v];
        let src = &data[offset + i * w..offset + (i + 1) * w];
        for (b, &j) in group.iter().enumerate() {
            let j = usize::from(j);
            if src[b / 8] & (1 << (b % 8)) == 0 {
                ended[j] = true;
            } else if ended[j] {
                return Err(invalid());
            } else {
                cur[j] += 1;
            }
        }
        if p > i {
            return Err(invalid());
        }
        let base = &levels[p * v..(p + 1) * v];
        let s = predictor(&cur, base, &limits);
        shifts.push(s as u8);
        let start = ids.len();
        for j in 0..v {
            let delta = cur[j].wrapping_sub(adjust(base[j], s, limits[j]));
            if delta != 0 {
                ids.push(j as u8);
                values.push(delta);
            }
        }
        counts.push((ids.len() - start) as u8);
        levels[i * v..(i + 1) * v].copy_from_slice(&cur);
    }
    let mut payload = data[..offset].to_vec();
    payload.extend(group);
    payload.push(v as u8);
    payload.extend(counts);
    payload.extend(shifts);
    payload.extend(ids);
    payload.extend(values);
    payload.extend(&data[offset + n * w..]);
    let mut out = MAGIC.to_vec();
    out.extend(zstd::bulk::compress(&payload, 15)?);
    Ok(out)
}
pub fn decode(
    data: &[u8],
    header: &[u8],
    parents: &[usize],
    w: usize,
    v: usize,
    size: usize,
) -> io::Result<Vec<u8>> {
    let n = parents.len();
    let d = w * 8;
    let offset = header.len() + 8;
    let frame = data.strip_prefix(MAGIC).ok_or_else(invalid)?;
    let payload = zstd::bulk::decompress(frame, size + d + 1 + 2 * n * (v + 1))?;
    if !payload.starts_with(header) || payload.len() < offset + d + 1 + 2 * n {
        return Err(invalid());
    }
    let group = &payload[offset..offset + d];
    let symbols = usize::from(payload[offset + d]);
    if symbols != v && symbols != v + 1 {
        return Err(invalid());
    }
    let v = symbols;
    let mut limits = vec![0u8; v];
    for &j in group {
        let l = limits.get_mut(usize::from(j)).ok_or_else(invalid)?;
        *l = l.checked_add(1).ok_or_else(invalid)?;
    }
    let mut part = &payload[offset + d + 1..];
    let (counts, rest) = part.split_at(n);
    let (shifts, rest) = rest.split_at(n);
    let total: usize = counts.iter().map(|&x| usize::from(x)).sum();
    if rest.len() < 2 * total {
        return Err(invalid());
    }
    let (ids, rest) = rest.split_at(total);
    let (values, rest) = rest.split_at(total);
    part = rest;
    if part.len() != size - offset - n * w {
        return Err(invalid());
    }
    let mut levels = vec![0u8; n * v];
    let mut out = payload[..offset].to_vec();
    out.resize(offset + n * w, 0);
    let mut at = 0;
    for (i, &p) in parents.iter().enumerate() {
        if p > i {
            return Err(invalid());
        }
        for j in 0..v {
            levels[i * v + j] = adjust(levels[p * v + j], shifts[i] as i8, limits[j]);
        }
        for _ in 0..counts[i] {
            let j = usize::from(ids[at]);
            if j >= v {
                return Err(invalid());
            }
            let l = &mut levels[i * v + j];
            *l = l.wrapping_add(values[at]);
            if *l > limits[j] {
                return Err(invalid());
            }
            at += 1;
        }
        let mut used = vec![0; v];
        for (b, &j) in group.iter().enumerate() {
            let j = usize::from(j);
            if used[j] < levels[i * v + j] {
                out[offset + i * w + b / 8] |= 1 << (b % 8);
            }
            used[j] += 1;
        }
    }
    out.extend(part);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordinal_rows_restore_every_bit_and_reject_changed_layouts() {
        let header = b"BGATES1\ntest\n";
        let mut raw = header.to_vec();
        raw.extend([0; 8]);
        let offset = raw.len();
        raw.extend([0b00000011, 0b00000111, 0b00001111, 0b01010111]);
        raw.extend(b"head and body");
        let group = [0, 1, 0, 1, 0, 1, 0, 1];
        let parents = [0, 0, 1, 0];
        let packed = encode(&raw, offset, &parents, &group, 2).unwrap();
        assert_eq!(
            decode(&packed, header, &parents, 1, 2, raw.len()).unwrap(),
            raw
        );
        assert!(decode(&packed, b"wrong", &parents, 1, 2, raw.len()).is_err());
        assert!(decode(&packed, header, &parents, 1, 2, raw.len() + 1).is_err());
        raw[offset] = 0b01000000;
        assert!(encode(&raw, offset, &parents, &group, 2).is_err());
    }
}
