//! Fit a binary softmax layer exactly on each observed suffix. The stored
//! network uses one-bit synapses and Boolean ANDs; only the output sums votes.
use super::*;

type Map<V> = HashMap<u64, V, BuildHasherDefault<Identity>>;

pub(super) fn scores(m: &Model, context: &[u8]) -> Vec<i16> {
    let mut x = vec![0; m.vocab.len()];
    for l in &m.layers {
        if let Some(h) = l.context(context) {
            for (c, v) in x.iter_mut().enumerate() {
                *v += l.vote(mix(h ^ c as u64));
            }
        }
    }
    x
}

pub(super) fn loss(x: &[i16], y: usize) -> f64 {
    let best = *x.iter().max().unwrap();
    let z: f64 = x.iter().map(|v| (f64::from(*v - best) / SCALE).exp()).sum();
    z.ln() + f64::from(best - x[y]) / SCALE
}

struct Context {
    position: usize,
    // Most higher-order suffixes occur with only one or two targets.
    counts: Vec<(usize, u32, [u64; 4])>,
}

// Every optimum is a prefix when classes are sorted by (g*n_i-cost)/p_i.
// At a minimizing set the tangent upper bound of the concave log term is
// tight, and the same set minimizes that additive bound.
fn select(counts: &[(usize, f64)], probs: &[f64], gain: f64, cost: f64) -> Vec<usize> {
    let n: f64 = counts.iter().map(|c| c.1).sum();
    let mut order: Vec<_> = counts
        .iter()
        .map(|&(c, k)| (c, gain * k - cost))
        .filter(|&(_, net)| net > 0.0)
        .collect();
    order.sort_unstable_by(|&(a, x), &(b, y)| {
        (y * probs[a]).total_cmp(&(x * probs[b])).then(a.cmp(&b))
    });
    let (mut mass, mut saved, mut best, mut length) = (0.0, 0.0, 0.0, 0);
    for (i, &(c, net)) in order.iter().enumerate() {
        saved += net;
        mass += probs[c];
        let benefit = saved - n * (gain.exp_m1() * mass).ln_1p();
        if benefit > best {
            best = benefit;
            length = i + 1;
        }
    }
    order[..length].iter().map(|p| p.0).collect()
}

pub(super) fn train(
    m: &mut Model,
    data: &[u8],
    max_order: u8,
    rounds: usize,
    gain: u8,
    cost: f64,
    bits: usize,
    kn: f64,
    fold: bool,
) {
    let mut index = [0; 256];
    for (i, &c) in m.vocab.iter().enumerate() {
        index[c as usize] = i;
    }
    for order in 0..=max_order {
        let mut ctx: Map<Context> = Map::default();
        let stub = Layer {
            order,
            fold,
            gain,
            pos: Bank::default(),
            neg: Bank::default(),
        };
        for p in 0..data.len() - 1 {
            let start = p - p % T;
            let Some(h) = stub.context(&data[start..=p]) else {
                continue;
            };
            let target = index[data[p + 1] as usize];
            let left = if p - start + 1 > order as usize {
                index[data[p - order as usize] as usize]
            } else {
                m.vocab.len()
            };
            let row = ctx.entry(h).or_insert_with(|| Context {
                position: p,
                counts: vec![],
            });
            let slot = if let Some(i) = row.counts.iter().position(|c| c.0 == target) {
                i
            } else {
                row.counts.push((target, 0, [0; 4]));
                row.counts.len() - 1
            };
            let c = &mut row.counts[slot];
            c.1 += 1;
            c.2[left / 64] |= 1 << (left % 64);
        }
        // Parent predictions are constant within a group. Memoize per
        // parent suffix so fitting never runs all earlier gates per example.
        let parent = Layer {
            order: order.saturating_sub(1),
            fold,
            gain,
            pos: Bank::default(),
            neg: Bank::default(),
        };
        let mut parents: Map<Vec<i16>> = Map::default();
        let mut groups = Vec::new();
        for (h, row) in ctx {
            let context = &data[row.position - row.position % T..=row.position];
            let ph = parent.context(context).unwrap();
            let base = parents.entry(ph).or_insert_with(|| scores(m, context));
            if row.counts.iter().map(|c| c.1).sum::<u32>() as f64 * f64::from(gain) / SCALE <= cost
            {
                continue;
            }
            let counts = row
                .counts
                .into_iter()
                .map(|(c, n, preceding)| {
                    let distinct = f64::from(preceding.iter().map(|w| w.count_ones()).sum::<u32>());
                    (
                        c,
                        if kn > 0.0 {
                            distinct * (f64::from(n) / distinct).powf(1.0 - kn)
                        } else {
                            f64::from(n)
                        },
                    )
                })
                .collect::<Vec<_>>();
            groups.push((h, base.clone(), counts));
        }
        drop(parents);
        for r in 0..rounds {
            let gain = if order < 2 && r == 0 {
                gain * 2
            } else if r == 0 {
                gain
            } else {
                gain.div_ceil(2)
            };
            let mut keys = Vec::new();
            for (h, x, counts) in &groups {
                let mut p: Vec<_> = x.iter().map(|&v| (f64::from(v) / SCALE).exp()).collect();
                let z: f64 = p.iter().sum();
                for q in &mut p {
                    *q /= z;
                }
                for c in select(counts, &p, f64::from(gain) / SCALE, cost) {
                    keys.push(mix(*h ^ c as u64));
                }
            }
            if keys.is_empty() {
                break;
            }
            let bank = Bank::fit(keys, bits);
            let layer = Layer {
                order,
                fold,
                gain,
                pos: bank,
                neg: Bank::default(),
            };
            if r + 1 < rounds {
                for (h, x, _) in &mut groups {
                    for (c, v) in x.iter_mut().enumerate() {
                        *v += layer.vote(mix(*h ^ c as u64));
                    }
                }
            }
            m.layers.push(layer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_rule_matches_exhaustive_subsets() {
        let p = [0.02, 0.25, 0.5, 0.23];
        for counts in [[1., 3., 4., 8.], [5., 0., 0., 6.], [10., 3., 20., 10.]] {
            for g in [0.4_f64, 1., 2.2] {
                for cost in [0.0, 0.5, 2.0] {
                    let score = |set: &[usize]| {
                        g * set.iter().map(|&i| counts[i]).sum::<f64>()
                            - cost * set.len() as f64
                            - counts.iter().sum::<f64>()
                                * (g.exp_m1() * set.iter().map(|&i| p[i]).sum::<f64>()).ln_1p()
                    };
                    let got = select(
                        &counts.into_iter().enumerate().collect::<Vec<_>>(),
                        &p,
                        g,
                        cost,
                    );
                    for mask in 0..16 {
                        let alt: Vec<_> = (0..4).filter(|i| mask >> i & 1 != 0).collect();
                        assert!(score(&got) + 1e-10 >= score(&alt));
                    }
                }
            }
        }
    }
}
