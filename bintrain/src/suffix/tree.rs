use super::*;

// Agglomerate labels with similar preceding text. The merge cost is the
// amount of context/label mutual information the coarser alphabet loses.
pub(super) fn learned(train: &[u8], vocab: &[u8], regularizer: f64) -> Tree {
    const BINS: usize = 512;
    let mut groups: Vec<Vec<u8>> = vocab.iter().map(|&c| vec![c]).collect();
    let mut hist = vec![vec![0u32; BINS]; groups.len()];
    let mut ix = [0; 256];
    for (i, &c) in vocab.iter().enumerate() {
        ix[c as usize] = i;
    }
    for (p, w) in train.windows(2).enumerate() {
        let c = ix[w[1] as usize];
        hist[c][w[0] as usize] += 1;
        if p % T != 0 {
            let key = u64::from(train[p - 1]) * 256 + u64::from(w[0]);
            hist[c][128 + (mix(key) % 384) as usize] += 1;
        }
    }
    let xlogx: Vec<_> = (0..=2 * train.len())
        .map(|n| {
            if n == 0 {
                0.0
            } else {
                n as f64 * (n as f64).ln()
            }
        })
        .collect();
    let mut sizes: Vec<usize> = hist
        .iter()
        .map(|v| v.iter().map(|&c| c as usize).sum())
        .collect();
    let n = 2 * groups.len() - 1;
    let mut costs = vec![vec![f64::INFINITY; n]; n];
    let mut path = vec![vec![]; 256];
    for j in 1..n {
        if j >= groups.len() {
            break;
        }
        for i in 0..j {
            costs[j][i] = cost(&hist[i], &hist[j], sizes[i], sizes[j], &xlogx, regularizer);
        }
    }
    while groups.len() < n {
        let mut best = (f64::INFINITY, 0, 0);
        for j in 1..groups.len() {
            for i in 0..j {
                if costs[j][i] < best.0 {
                    best = (costs[j][i], i, j);
                }
            }
        }
        let (_, a, b) = best;
        let id = (groups.len() - vocab.len()) as u8;
        for (g, bit) in [(a, false), (b, true)] {
            for &c in &groups[g] {
                path[c as usize].push((id, bit));
            }
        }
        let mut merged = std::mem::take(&mut groups[a]);
        merged.append(&mut groups[b]);
        let row: Vec<_> = hist[a].iter().zip(&hist[b]).map(|(x, y)| x + y).collect();
        let size = sizes[a] + sizes[b];
        let j = groups.len();
        for i in 0..j {
            for removed in [a, b] {
                costs[i.max(removed)][i.min(removed)] = f64::INFINITY;
            }
            if !groups[i].is_empty() {
                costs[j][i] = cost(&hist[i], &row, sizes[i], size, &xlogx, regularizer);
            }
        }
        sizes.push(size);
        groups.push(merged);
        hist.push(row);
    }
    for p in &mut path {
        p.reverse();
        assert!(p.len() <= MAX_DEPTH);
    }
    path
}

fn cost(a: &[u32], b: &[u32], na: usize, nb: usize, x: &[f64], reg: f64) -> f64 {
    let conditional: f64 = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| x[(a + b) as usize] - x[a as usize] - x[b as usize])
        .sum();
    x[na + nb] - x[na] - x[nb] - conditional + reg * (na + nb) as f64
}
