//! Lossless storage of an ordinary packed model. XOR each context input row
//! with its parent, then group corresponding byte lanes for entropy coding.
//! Decoding restores the original BGATES1 tensor bytes before inference.
use std::io::{self, Read};
const MAGIC: &[u8] = b"BCZ1";
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid context checkpoint")
}
fn transpose_delta(
    src: &[u8],
    parents: &[usize],
    width: usize,
    decode: bool,
) -> io::Result<Vec<u8>> {
    if src.len() != parents.len().checked_mul(width).ok_or_else(invalid)? {
        return Err(invalid());
    }
    let mut result = vec![0; src.len()];
    for (row, &parent) in parents.iter().enumerate() {
        if parent > row {
            return Err(invalid());
        }
        for byte in 0..width {
            let i = row * width + byte;
            let j = byte * parents.len() + row;
            let p = parent * width + byte;
            if decode {
                result[i] = src[j] ^ if parent == row { 0 } else { result[p] };
            } else {
                result[j] = src[i] ^ if parent == row { 0 } else { src[p] };
            }
        }
    }
    Ok(result)
}
pub fn encode(
    mut data: Vec<u8>,
    offset: usize,
    parents: &[usize],
    width: usize,
) -> io::Result<Vec<u8>> {
    let end = offset + parents.len() * width;
    let coded = transpose_delta(&data[offset..end], parents, width, false)?;
    data[offset..end].copy_from_slice(&coded);
    let mut out = MAGIC.to_vec();
    out.extend(zstd::bulk::compress(&data, 12)?);
    Ok(out)
}
pub fn decode(
    data: Vec<u8>,
    header: &[u8],
    parents: &[usize],
    width: usize,
    size: usize,
) -> io::Result<Vec<u8>> {
    let Some(frame) = data.strip_prefix(MAGIC) else {
        return Ok(data);
    };
    let mut raw = Vec::new();
    zstd::stream::Decoder::new(frame)?
        .take(size as u64 + 1)
        .read_to_end(&mut raw)?;
    let offset = header.len() + 8;
    let end = offset + parents.len() * width;
    if raw.len() != size || !raw.starts_with(header) || end > raw.len() {
        return Err(invalid());
    }
    let original = transpose_delta(&raw[offset..end], parents, width, true)?;
    raw[offset..end].copy_from_slice(&original);
    Ok(raw)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arbitrary_rows_round_trip() {
        let head = b"weights\n";
        let mut raw = head.to_vec();
        raw.extend([0; 8]);
        raw.extend(0..32);
        raw.extend(b"trailer");
        let parents = [0, 1, 0, 2];
        let compressed = encode(raw.clone(), head.len() + 8, &parents, 8).unwrap();
        assert!(decode(compressed.clone(), head, &parents, 8, raw.len() - 1).is_err());
        assert_eq!(
            decode(compressed, head, &parents, 8, raw.len()).unwrap(),
            raw
        );
    }
}
