//! Build a bounded context dictionary on a sample, then count the retained
//! candidates over the training split. All held-out tables exclude the same
//! alternating 512-symbol folds that the Rust residual fitter samples.
#[path = "../prose_codec.rs"]
mod prose_codec;
use std::{
    collections::HashMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
};
const DEPTH: usize = 8;
fn parent(key: u64) -> u64 {
    key & !(255u64 << (8 * ((63 - key.leading_zeros()) / 8)))
}
fn prefixes(seq: &[u8], p: usize) -> impl Iterator<Item = u64> + '_ {
    seq[p.saturating_sub(DEPTH - 1)..=p]
        .iter()
        .rev()
        .enumerate()
        .scan(0u64, |key, (i, &x)| {
            *key |= (u64::from(x) + 1) << (8 * i);
            Some(*key)
        })
}
fn distribution(count: &[u32], back: &[f32], out: &mut [f32]) {
    let total: u32 = count.iter().sum();
    if total == 0 {
        out.copy_from_slice(back);
        return;
    }
    let types = count.iter().filter(|&&n| n != 0).count() as f64;
    // Interpolated absolute discounting with one additional prior count.
    let prior = 0.75 * types + 1.;
    let denom = f64::from(total) + 1.;
    for ((to, &n), &p) in out.iter_mut().zip(count).zip(back) {
        *to = (((f64::from(n) - 0.75).max(0.) + prior * f64::from(p)) / denom) as f32;
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "--check") {
        assert!(args.len() >= 4, "prose_prepare --check CODEBOOK FILE...");
        let codec = prose_codec::Codec::load(&args[2]);
        for path in &args[3..] {
            let raw = fs::read(path).unwrap();
            let mut offset = 0;
            for id in codec.encode_pieces(&raw) {
                let piece = &codec.pieces()[usize::from(id)];
                assert_eq!(piece, &raw[offset..offset + piece.len()]);
                offset += piece.len();
            }
            assert_eq!(raw.len(), offset);
            let mut prefix = None;
            let mut offset = 0;
            for symbol in codec.encode(&raw) {
                let piece = codec.decode_symbol(&mut prefix, usize::from(symbol));
                assert_eq!(piece, &raw[offset..offset + piece.len()]);
                offset += piece.len();
            }
            assert!(prefix.is_none());
            assert_eq!(raw.len(), offset);
            println!("{} bytes round-tripped in both encodings", raw.len());
        }
        return;
    }
    assert_eq!(args.len(), 4, "prose_prepare RAW CORPUS_DIR ROWS");
    let root = Path::new(&args[2]);
    let budget: usize = args[3].parse().unwrap();
    let codec = prose_codec::Codec::load(root.join("pieces.bin").to_str().unwrap());
    let v = codec.symbols;
    let raw = fs::read(&args[1]).unwrap();
    let seq = codec.encode(&raw);
    // Verify the complete training stream round-trips before fitting anything.
    let mut prefix = None;
    let mut pos = 0;
    for &code in &seq {
        let piece = codec.decode_symbol(&mut prefix, usize::from(code));
        assert_eq!(&raw[pos..pos + piece.len()], piece);
        pos += piece.len();
    }
    assert_eq!(pos, raw.len());
    assert!(prefix.is_none());
    fs::write(root.join("codes.bin"), &seq).unwrap();
    let train = &seq[..seq.len() * 9 / 10];
    eprintln!(
        "{} bytes, {} codes, {} fit codes",
        raw.len(),
        seq.len(),
        train.len()
    );
    let stride = (train.len() / 3_000_000).max(1);
    let mut freq: HashMap<u64, u32> = HashMap::new();
    for (i, &_) in train[..train.len() - 1].iter().enumerate() {
        if (i / 512) % stride != 0 {
            continue;
        }
        for key in prefixes(train, i).skip(1) {
            *freq.entry(key).or_default() += 1;
        }
    }
    let mut candidates: Vec<_> = freq.into_iter().filter(|&(_, n)| n >= 2).collect();
    candidates.sort_unstable_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
    candidates.truncate(3 * budget);
    let mut keys: Vec<u64> = (1..=v as u64)
        .chain(candidates.iter().map(|r| r.0))
        .collect();
    keys.sort_unstable(); // shorter contexts precede their children
    let ids: HashMap<_, _> = keys.iter().copied().zip(0..).collect();
    let n = keys.len();
    let mut counts = [vec![0u32; n * v], vec![0u32; n * v]];
    for p in 0..train.len() - 1 {
        let y = usize::from(train[p + 1]);
        let c = &mut counts[(p / 512) % 2];
        for key in prefixes(train, p) {
            if let Some(&id) = ids.get(&key) {
                c[id * v + y] += 1;
            }
        }
    }
    eprintln!("counted {} candidate contexts", n);
    let uniform = vec![1. / v as f32; v];
    let ancestor = |key: u64, map: &HashMap<u64, usize>| {
        let mut k = parent(key);
        while k > 0 {
            if let Some(&row) = map.get(&k) {
                return Some(row);
            }
            k = parent(k);
        }
        None
    };
    let mut gains = vec![0.; n];
    for f in 0..2 {
        let mut prob = vec![0f32; n * v];
        for (id, &key) in keys.iter().enumerate() {
            let (prev, next) = prob.split_at_mut(id * v);
            let back = ancestor(key, &ids).map_or(&uniform[..], |p| &prev[p * v..(p + 1) * v]);
            let out = &mut next[..v];
            distribution(&counts[f][id * v..(id + 1) * v], back, out);
            for j in 0..v {
                let h = counts[1 - f][id * v + j];
                if h > 0 {
                    gains[id] += f64::from(h) * (f64::from(out[j]).ln() - f64::from(back[j]).ln());
                }
            }
        }
    }
    let mut kept: Vec<usize> = (v..n).collect();
    kept.sort_unstable_by(|&a, &b| gains[b].total_cmp(&gains[a]).then(a.cmp(&b)));
    kept.truncate(budget - v);
    kept.sort_unstable_by_key(|&i| keys[i].to_le_bytes()); // front coding
    let order: Vec<_> = (0..v).chain(kept).collect();
    let final_ids: HashMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(id, &i)| (keys[i], id))
        .collect();
    let mut dict = b"CTX1".to_vec();
    dict.push(v as u8);
    dict.extend((0..v).map(|j| j as u8));
    let mut last = Vec::new();
    for &i in &order[v..] {
        let bytes = keys[i].to_le_bytes();
        let len = bytes.iter().position(|&b| b == 0).unwrap_or(8);
        let word = &bytes[..len];
        let prefix = word.iter().zip(&last).take_while(|(a, b)| a == b).count();
        dict.push((16 * prefix + len - prefix) as u8);
        dict.extend_from_slice(&word[prefix..]);
        last = word.to_vec();
    }
    let sig = dict.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    fs::write(root.join("contexts.bin"), dict).unwrap();
    for (name, fold) in [("held0", Some(1)), ("held1", Some(0)), ("targets", None)] {
        let mut writer =
            BufWriter::new(fs::File::create(root.join(format!("{name}.bin"))).unwrap());
        writer.write_all(b"TGT1").unwrap();
        writer.write_all(&sig.to_le_bytes()).unwrap();
        for x in [order.len(), v] {
            writer.write_all(&(x as u32).to_le_bytes()).unwrap();
        }
        let mut prob = vec![0f32; order.len() * v];
        let mut cs = vec![0; v];
        for (id, &i) in order.iter().enumerate() {
            let (prev, next) = prob.split_at_mut(id * v);
            let back =
                ancestor(keys[i], &final_ids).map_or(&uniform[..], |p| &prev[p * v..(p + 1) * v]);
            for (j, cell) in cs.iter_mut().enumerate() {
                *cell = fold.map_or_else(
                    || counts[0][i * v + j] + counts[1][i * v + j],
                    |f: usize| counts[f][i * v + j],
                );
            }
            distribution(&cs, back, &mut next[..v]);
            for &p in &next[..v] {
                writer
                    .write_all(&(0.999999 * p + 0.000001 / v as f32).to_le_bytes())
                    .unwrap();
            }
        }
        writer.flush().unwrap();
    }
}
