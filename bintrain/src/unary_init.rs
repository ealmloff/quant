//! Initialize a dense binary vocabulary head and binary embeddings with
//! thermometer codes. A lane assigned to symbol j has a positive head
//! weight in row j and negative weights elsewhere. A lane flip therefore
//! shifts just that symbol's relative logit by four times the logit scale.
use crate::{BitT, Model};

fn set(table: &mut BitT, row: usize, column: usize, on: bool) {
    let i = row * table.nb() + column;
    if (table.s[i] > 0) != on {
        table.flip(i)
    }
}

pub fn fit(model: &mut Model, tokens: &[u16], path: &str, penalty: f64, common_shift: bool) {
    let dict = model
        .context_vocab
        .as_ref()
        .expect("unary initialization needs a context vocabulary");
    let n = dict.len();
    let v = model.v;
    let d = model.d;
    assert!(dict.classes.iter().copied().eq(0..n) && model.fin.is_none() && model.tree.is_none());
    assert!(v <= 255 && model.logit_scale() > 0. && penalty >= 0.);
    let data = std::fs::read(path).expect("read target distributions");
    assert_eq!(&data[..4], b"TGT1");
    assert_eq!(
        u64::from_le_bytes(data[4..12].try_into().unwrap()),
        dict.signature
    );
    assert_eq!(
        u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize,
        n
    );
    assert_eq!(
        u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize,
        v
    );
    assert_eq!(data.len(), 20 + 4 * n * v);
    let mut freq = vec![1.; v];
    for &t in tokens {
        freq[usize::from(t)] += 1.;
    }
    let scale = model.logit_scale();
    let step = 4. * scale;
    let total = freq.iter().sum::<f64>();
    let prior: Vec<_> = freq.iter().map(|f| (f / total).ln()).collect();
    let mut lanes = vec![0usize; v];
    // Diminishing returns allocate extra dynamic range to frequent targets.
    for _ in 0..d {
        let j = (0..v)
            .max_by(|&a, &b| {
                let value = |i: usize| freq[i].powf(0.2) / (1. + lanes[i] as f64);
                value(a).total_cmp(&value(b))
            })
            .unwrap();
        lanes[j] += 1;
    }
    let mut group = vec![];
    // Interleave the groups so each attention head sees several characters.
    for depth in 0..*lanes.iter().max().unwrap() {
        for (j, &k) in lanes.iter().enumerate() {
            if depth < k {
                group.push((j, depth));
            }
        }
    }
    for j in 0..v {
        model.hb[j] = (prior[j] / scale).round() as i32;
        for (b, &(id, _)) in group.iter().enumerate() {
            set(&mut model.head, j, b, id == j);
        }
    }
    model.unary_groups = Some(group.iter().map(|&(id, _)| id as u8).collect());
    let mut codes = vec![0u8; n * v];
    let logits: Vec<Vec<_>> = (0..v)
        .map(|j| {
            (0..=lanes[j])
                .map(|l| f64::from(model.hb[j]) * scale + (l as f64 - lanes[j] as f64 / 2.) * step)
                .collect()
        })
        .collect();
    let weights: Vec<Vec<_>> = logits
        .iter()
        .map(|row| row.iter().map(|z| z.exp()).collect())
        .collect();
    let mut levels = vec![0; v];
    let mut best = levels.clone();
    let mut log_target = vec![0.; v];
    for (row, bytes) in data[20..].chunks_exact(v * 4).enumerate() {
        let q: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())))
            .collect();
        assert!(q.iter().all(|&x| x > 0.) && (q.iter().sum::<f64>() - 1.).abs() < 1e-4);
        for j in 0..v {
            log_target[j] = q[j].ln() - f64::from(model.hb[j]) * scale;
        }
        let mut best_loss = f64::INFINITY;
        // A common offset leaves softmax unchanged. Search over it to reduce
        // saturation and rounding error at a fixed binary width.
        for k in -40..=48 {
            let offset = f64::from(k) * step / 8.;
            let inv = 1. / offset.exp();
            let (mut z, mut expected, mut changed) = (0., 0., 0.);
            let parent = dict.parents[row];
            let mut shifts = [0u16; 25];
            for j in 0..v {
                levels[j] = ((log_target[j] + offset) / step + lanes[j] as f64 / 2.)
                    .round()
                    .clamp(0., lanes[j] as f64) as usize;
                if common_shift && levels[j] > 0 && levels[j] < lanes[j] {
                    let delta =
                        (levels[j] as isize - isize::from(codes[parent * v + j])).clamp(-12, 12);
                    shifts[(delta + 12) as usize] += 1;
                }
            }
            let shift = if common_shift && row != parent {
                let mode = (0usize..25)
                    .max_by_key(|&k| (shifts[k], std::cmp::Reverse(k.abs_diff(12usize))))
                    .unwrap();
                if shifts[mode] > 0 {
                    mode as isize - 12
                } else {
                    0
                }
            } else {
                0
            };
            for j in 0..v {
                let mut l = levels[j];
                if row != parent && penalty > 0. {
                    let old = (isize::from(codes[parent * v + j]) + shift)
                        .clamp(0, lanes[j] as isize) as usize;
                    let gain = (weights[j][old] - weights[j][l]) * inv
                        - q[j] * (logits[j][old] - logits[j][l]);
                    if gain <= penalty {
                        l = old;
                    } else {
                        changed += 1.;
                    }
                }
                levels[j] = l;
                z += weights[j][l];
                expected += q[j] * logits[j][l];
            }
            let loss = z.ln() - expected + changed * penalty;
            if loss < best_loss {
                best_loss = loss;
                best.copy_from_slice(&levels);
            }
        }
        for j in 0..v {
            codes[row * v + j] = u8::try_from(best[j]).unwrap();
        }
        for (b, &(id, depth)) in group.iter().enumerate() {
            set(&mut model.emb, row, b, depth < best[id]);
        }
    }
}
