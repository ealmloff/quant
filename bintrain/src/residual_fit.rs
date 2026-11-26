//! Stagewise corrections to unary byte logits. A signed prototype estimates
//! which hidden features predict excess occurrences of a byte. A separate
//! training sample selects the Hamming radius and output lane. Each fit
//! sees the packed residuals left by the preceding attention/MLP sublayer.
use crate::{bit, gate_fit, unary_init, Lin, Model, Rng, Rule, T};

struct Window {
    rows: [usize; T],
    bytes: [u16; T],
    state: Vec<u64>,
    hidden: Vec<u64>,
    targets: [u16; T],
}

fn samples(
    model: &mut Model,
    train: &[u16],
    n: usize,
    held: [&str; 2],
    penalty: f64,
    shift: bool,
) -> Vec<Window> {
    // Use conditional counts from the opposite fold. Vocabulary selection
    // and the global class prior use all training text.
    let original = model.emb.w.clone();
    let head = model.head.w.clone();
    let bias = model.hb.clone();
    let mut rng = Rng(0x312f117);
    let mut samples = Vec::with_capacity(n);
    for (fold, path) in held.into_iter().enumerate() {
        unary_init::fit(model, train, path, penalty, shift);
        let dict = model.context_vocab.as_ref().unwrap();
        for _ in 0..n / 2 {
            let s = loop {
                let i = rng.below(train.len() - T);
                if i / 512 % 2 == fold && i / 512 == (i + T - 1) / 512 {
                    break i;
                }
            };
            let ids = &train[s..s + T];
            let state = (0..T)
                .flat_map(|p| {
                    model
                        .emb
                        .row(dict.classes[dict.row(ids, p)])
                        .iter()
                        .copied()
                })
                .collect();
            samples.push(Window {
                bytes: ids.try_into().unwrap(),
                rows: std::array::from_fn(|p| dict.row(ids, p)),
                state,
                hidden: vec![0; T * model.w],
                targets: train[s + 1..s + T + 1].try_into().unwrap(),
            });
        }
    }
    // unary_init writes packed weights and the byte-wide training mirror.
    model.emb.w = original;
    for (i, s) in model.emb.s.iter_mut().enumerate() {
        *s = if bit(&model.emb.w, i) { 1 } else { -1 };
    }
    assert_eq!(
        model.head.w, head,
        "residual fitting requires a frozen unary head"
    );
    assert_eq!(
        model.hb, bias,
        "residual fitting requires the original integer head bias"
    );
    samples
}

fn probabilities(m: &Model, state: &[u64], p: &mut [f64]) {
    m.logits(state, p);
    let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    p.iter_mut().for_each(|v| *v = (*v - hi).exp());
    let sum = p.iter().sum::<f64>();
    p.iter_mut().for_each(|v| *v /= sum);
}

/// Fit dense threshold features from pairs of byte classes. Each class is
/// represented by a bitwise majority of three samples. The difference of
/// the two prototypes gives a binary separating direction on differing lanes.
/// On tied coordinates retain the existing sign. The integer threshold
/// places the decision boundary halfway between the two prototype scores.
fn fit_features(model: &mut Model, pool: &[Window], l: usize, mlp: bool, rng: &mut Rng) {
    let w = model.w;
    let d = model.d;
    let mut current = vec![Vec::new(); model.v];
    let mut following = vec![Vec::new(); model.v];
    for n in (0..pool.len()).step_by(2) {
        for t in 0..T {
            let id = n * T + t;
            current[usize::from(pool[n].bytes[t])].push(id);
            following[usize::from(pool[n].targets[t])].push(id);
        }
    }
    let classes: Vec<_> = (0..model.v)
        .filter(|&j| !current[j].is_empty() && !following[j].is_empty())
        .collect();
    assert!(classes.len() > 1);
    let projection = if mlp {
        &mut model.layers[l].m1
    } else {
        &mut model.layers[l].qkv
    };
    for lane in 0..d {
        let a = rng.below(classes.len());
        let b = (a + 1 + rng.below(classes.len() - 1)) % classes.len();
        let (a, b) = (classes[a], classes[b]);
        // A query estimates the next byte class. An aligned key estimates
        // the current byte class at a candidate earlier position.
        for which in 0..(if mlp { 1 } else { 3 }) {
            let indices = if which == 0 { &following } else { &current };
            let draw = |class: usize, rng: &mut Rng| {
                let group = &indices[class];
                std::array::from_fn::<_, 3, _>(|_| {
                    let id = group[rng.below(group.len())];
                    &pool[id / T].state[id % T * w..(id % T + 1) * w]
                })
            };
            let (pos, neg) = (draw(a, rng), draw(b, rng));
            let row = which * d + lane;
            let mut threshold = 0;
            let weights: Vec<_> = projection
                .b
                .row(row)
                .iter()
                .enumerate()
                .map(|(i, &old)| {
                    let maj =
                        |x: [&[u64]; 3]| (x[0][i] & x[1][i]) | ((x[0][i] ^ x[1][i]) & x[2][i]);
                    let (p, n) = (maj(pos), maj(neg));
                    let different = p ^ n;
                    let bits = (old & !different) | (p & different);
                    threshold +=
                        (bits ^ p).count_ones() as i32 + (bits ^ n).count_ones() as i32 - 64;
                    bits
                })
                .collect();
            gate_fit::set_row(projection, row, &weights);
            projection.th[row] = threshold;
        }
    }
}

/// Pair occurrences with the same original context row inside the same
/// count fold. Cyclic shifts preserve each row's empirical distribution.
/// Keep the radius-fitting half out of prototype estimation.
fn donors(samples: &[Window], num_rows: usize) -> Vec<usize> {
    let mut pairs: Vec<_> = (0..samples.len() * T).collect();
    let half = samples.len() / 2;
    let mut groups = vec![Vec::new(); num_rows];
    let mut rng = Rng(713944);
    for first in [0, half] {
        for n in (first..first + half).step_by(2) {
            for (t, &r) in samples[n].rows.iter().enumerate() {
                groups[r].push(n * T + t);
            }
        }
        for group in &mut groups {
            if group.len() > 1 {
                let shift = 1 + rng.below(group.len() - 1);
                for (i, &id) in group.iter().enumerate() {
                    pairs[id] = group[(i + shift) % group.len()];
                }
            }
            group.clear();
        }
    }
    pairs
}

fn prototypes(m: &Model, samples: &[Window], threads: usize, pairs: Option<&[usize]>) -> Vec<u64> {
    let (d, v, w) = (m.d, m.v, m.w);
    let chunk = samples.len().div_ceil(threads);
    let (count, corr) = std::thread::scope(|scope| {
        let jobs: Vec<_> = samples
            .chunks(chunk)
            .enumerate()
            .map(|(index, part)| {
                scope.spawn(move || {
                    let mut count = vec![0i32; v + 1];
                    let mut corr = vec![0i32; (v + 1) * d];
                    let mut p = vec![0.; v];
                    let mut signs = vec![0; d];
                    let mut donor_signs = vec![0; d];
                    for (n, ex) in part
                        .iter()
                        .enumerate()
                        .filter(|(n, _)| (n + index * chunk) % 2 == 0)
                    {
                        let mut rng = Rng(0x94129 + (index * chunk + n) as u64);
                        for t in 0..T {
                            crate::unpack(&ex.hidden[t * w..(t + 1) * w], &mut signs);
                            if let Some(pairs) = pairs {
                                let id = pairs[(index * chunk + n) * T + t];
                                if id == (index * chunk + n) * T + t {
                                    continue;
                                }
                                let token = id % T;
                                crate::unpack(
                                    &samples[id / T].hidden[token * w..(token + 1) * w],
                                    &mut donor_signs,
                                );
                                for (x, other) in signs.iter_mut().zip(&donor_signs) {
                                    *x -= other;
                                }
                            }
                            probabilities(m, &ex.state[t * w..(t + 1) * w], &mut p);
                            let positive = usize::from(ex.targets[t]);
                            count[v] += 1;
                            for (a, b) in corr[v * d..].iter_mut().zip(&signs) {
                                *a += b;
                            }
                            for _ in 0..3 {
                                let mut u = rng.f();
                                let negative = p
                                    .iter()
                                    .position(|q| {
                                        u -= q;
                                        u <= 0.
                                    })
                                    .unwrap_or(v - 1);
                                if negative == positive {
                                    continue;
                                }
                                for (j, sign) in [(positive, 1), (negative, -1)] {
                                    count[j] += sign;
                                    for (a, b) in corr[j * d..(j + 1) * d].iter_mut().zip(&signs) {
                                        *a += sign * b;
                                    }
                                }
                            }
                        }
                    }
                    (count, corr)
                })
            })
            .collect();
        let mut sums = (vec![0; v + 1], vec![0; (v + 1) * d]);
        for job in jobs {
            let (a, b) = job.join().unwrap();
            for (x, y) in sums.0.iter_mut().zip(a) {
                *x += y
            }
            for (x, y) in sums.1.iter_mut().zip(b) {
                *x += y
            }
        }
        sums
    });
    let mut proto = vec![0; v * w];
    for j in 0..v {
        for b in 0..d {
            let gain = i64::from(corr[j * d + b]) * i64::from(count[v])
                - i64::from(count[j]) * i64::from(corr[v * d + b]);
            proto[j * w + b / 64] |= u64::from(gain >= 0) << (b % 64);
        }
    }
    proto
}

/// Remove the per-row difference between the observed label frequency
/// and the initial model on the radius-fitting samples. A candidate
/// that fires equally often at every occurrence of a context should not
/// get credit for that context's unconditional training residual.
fn row_bias(m: &Model, pool: &[Window]) -> Vec<f64> {
    let rows = m.context_vocab.as_ref().unwrap().len();
    let mut bias = vec![0.; rows * m.v];
    let mut count = vec![0u32; rows];
    let mut p = vec![0.; m.v];
    for ex in pool.iter().skip(1).step_by(2) {
        for t in 0..T {
            let row = ex.rows[t];
            count[row] += 1;
            probabilities(m, &ex.state[t * m.w..(t + 1) * m.w], &mut p);
            let slice = &mut bias[row * m.v..(row + 1) * m.v];
            for (g, q) in slice.iter_mut().zip(&p) {
                *g -= q;
            }
            slice[usize::from(ex.targets[t])] += 1.;
        }
    }
    for (slice, n) in bias.chunks_exact_mut(m.v).zip(count) {
        for x in slice {
            *x /= f64::from(n.max(1));
        }
    }
    bias
}

const BIN: usize = 8;

fn train_gates(
    m: &Model,
    samples: &[Window],
    threads: usize,
    owners: &[u8],
    proto: &[u64],
    cost: f64,
    bias: Option<&[f64]>,
    fit_lanes: bool,
    gate_limit: usize,
) -> Vec<(usize, bool, usize)> {
    let (v, d, w) = (m.v, m.d, m.w);
    let bins = d / BIN + 1;
    let chunk = samples.len().div_ceil(threads);
    let step = 4. * m.logit_scale();
    let exp = [(-step).exp_m1(), step.exp_m1()];
    // A lane near the middle of a unary group makes the correction
    // conditional on the current residual as well as the upstream gate.
    let mut lanes = vec![Vec::new(); v];
    for (i, &owner) in owners.iter().enumerate() {
        lanes[usize::from(owner)].push(i);
    }
    let choices = if fit_lanes { 4 } else { 1 };
    let lanes: Vec<Vec<[usize; 2]>> = lanes
        .iter()
        .map(|group| {
            if group.is_empty() {
                return Vec::new();
            }
            let last = group.len() - 1;
            (0..choices)
                .map(|k| {
                    let i = last * k / (2 * choices);
                    [group[i], group[last - i]]
                })
                .collect()
        })
        .collect();
    let hist = std::thread::scope(|sc| {
        let jobs: Vec<_> = samples
            .chunks(chunk)
            .enumerate()
            .map(|(idx, part)| {
                let lanes = &lanes;
                sc.spawn(move || {
                    let mut hist = vec![[0.; 2]; v * bins * choices];
                    let mut p = vec![0.; v];
                    for (_, ex) in part
                        .iter()
                        .enumerate()
                        .filter(|(n, _)| (n + idx * chunk) % 2 == 1)
                    {
                        for t in 0..T {
                            let state = &ex.state[t * w..(t + 1) * w];
                            let h = &ex.hidden[t * w..(t + 1) * w];
                            probabilities(m, state, &mut p);
                            for j in 0..v {
                                let dist: usize = h
                                    .iter()
                                    .zip(&proto[j * w..(j + 1) * w])
                                    .map(|(a, b)| (a ^ b).count_ones() as usize)
                                    .sum();
                                let residual = f64::from(j == usize::from(ex.targets[t]))
                                    - bias.map_or(0., |g| g[ex.rows[t] * v + j]);
                                for up in 0..2 {
                                    let k = if up == 1 { dist } else { d - dist };
                                    let change = residual * (2 * up as i32 - 1) as f64 * step
                                        - (p[j] * exp[up]).ln_1p()
                                        - cost;
                                    for (c, pair) in lanes[j].iter().enumerate() {
                                        if bit(state, pair[up]) != (up == 1) {
                                            hist[(j * choices + c) * bins + k / BIN][up] += change;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    hist
                })
            })
            .collect();
        let mut hist = vec![[0.; 2]; v * bins * choices];
        for job in jobs {
            for (a, b) in hist.iter_mut().zip(job.join().unwrap()) {
                a[0] += b[0];
                a[1] += b[1];
            }
        }
        hist
    });
    let mut picked = vec![];
    for j in 0..v {
        for up in 0..2 {
            let mut best = 4.;
            let mut choice = None;
            for (c, pair) in lanes[j].iter().enumerate() {
                if up == 1 && pair[0] == pair[1] {
                    continue;
                }
                let start = (j * choices + c) * bins;
                let mut gain = 0.;
                for (i, bin) in hist[start..start + bins].iter().enumerate() {
                    gain += bin[up];
                    if gain > best {
                        best = gain;
                        choice = Some((pair[up], up == 1, ((i + 1) * BIN - 1).min(d)));
                    }
                }
            }
            if let Some(gate) = choice {
                picked.push((best, gate));
            }
        }
    }
    if picked.len() > gate_limit {
        // Each new dense gate costs one replacement weight row. Keep the
        // rows with the greatest estimated cross-entropy reduction.
        picked.sort_by(|a, b| b.0.total_cmp(&a.0));
        picked.truncate(gate_limit);
    }
    picked.into_iter().map(|(_, gate)| gate).collect()
}

fn install(lin: &mut Lin, d: usize, owners: &[u8], proto: &[u64], gates: &[(usize, bool, usize)]) {
    lin.th[d..].fill(-1 - d as i32);
    let w = d / 64;
    for &(b, up, r) in gates {
        let j = usize::from(owners[b]);
        let row: Vec<_> = proto[j * w..(j + 1) * w]
            .iter()
            .map(|x| if up { *x } else { !*x })
            .collect();
        gate_fit::set_row(lin, d + b, &row);
        lin.th[b] = if up { d as i32 } else { -1 - d as i32 };
        lin.th[d + b] = 2 * r as i32 - d as i32;
    }
}

pub struct Options<'a> {
    pub windows: usize,
    pub threads: usize,
    pub held: [&'a str; 2],
    pub penalty: f64,
    pub shift: bool,
    pub centered: bool,
    pub features: bool,
    pub debias: bool,
    pub fit_lanes: bool,
    pub cost: f64,
    pub cache_slots: usize,
    pub local_stages: bool,
    pub gate_limit: usize,
}

pub fn fit(model: &mut Model, train: &[u16], options: Options<'_>) {
    let Options {
        windows: n,
        threads,
        held,
        penalty,
        shift,
        centered,
        features,
        debias,
        fit_lanes,
        cost,
        cache_slots,
        local_stages,
        gate_limit,
    } = options;
    assert!(cost.is_finite() && cost >= 0.);
    assert!(
        train.len() > 512 + T,
        "both training folds need a complete window"
    );
    assert!(n >= 4 && n % 4 == 0 && threads > 0);
    assert!(
        matches!(model.rule, Rule::Gate)
            && model.fin.is_none()
            && model.tree.is_none()
            && model.attention_channels == 0
            && crate::MH == 1
    );
    assert!(model
        .layers
        .iter()
        .flat_map(|l| [&l.qkv, &l.ao, &l.m1, &l.m2])
        .all(|m| m.b.wi == model.w && m.b.m.is_empty()));
    let stages = model.layers.len() * 2;
    if local_stages {
        assert!(
            n % (4 * stages) == 0,
            "each sublayer needs equal proposal and radius samples from both folds"
        );
    }
    let all = samples(model, train, n, held, penalty, shift);
    let bias = debias.then(|| row_bias(model, &all));
    let owners = model.unary_groups.clone().unwrap();
    let (d, w) = (model.d, model.w);
    // The local objective estimates one sublayer's correction at the initial
    // embedding. Assign it disjoint examples from both folds. At inference
    // all learned layers still run sequentially on the actual residual.
    let mut pools = if local_stages {
        let mut groups: Vec<Vec<Window>> = (0..stages)
            .map(|_| Vec::with_capacity(n / stages))
            .collect();
        for (id, ex) in all.into_iter().enumerate() {
            groups[(id % (n / 2)) / (n / (2 * stages))].push(ex);
        }
        groups
    } else {
        vec![all]
    };
    let mut feature_rng = Rng(0x574823);
    for l in 0..model.layers.len() {
        for mlp in [false, true] {
            let stage = if local_stages {
                l * 2 + usize::from(mlp)
            } else {
                0
            };
            let pool = &mut pools[stage];
            let chunk = pool.len().div_ceil(threads);
            let pairs = centered.then(|| donors(pool, model.context_vocab.as_ref().unwrap().len()));
            if features {
                fit_features(model, pool, l, mlp, &mut feature_rng);
            }
            let m = &*model;
            std::thread::scope(|sc| {
                for part in pool.chunks_mut(chunk) {
                    sc.spawn(move || {
                        let mut tape = m.tape();
                        // The projection is frozen during this substage. Drop the
                        // cache before the next fitted projection can change.
                        if cache_slots > 0 && !mlp {
                            tape.l[l].q_cache =
                                Some(crate::projection_cache::Cache::new(cache_slots));
                        }
                        let mut mcache = (cache_slots > 0 && mlp)
                            .then(|| crate::projection_cache::Cache::new(cache_slots));
                        let mut near = vec![0; T * w];
                        for ex in part {
                            if mlp {
                                m.layers[l].m1.apply_cached(
                                    &ex.state,
                                    &mut ex.hidden,
                                    &mut near,
                                    &mut mcache,
                                );
                            } else {
                                m.attend(l, &ex.state, &mut tape.l[l], 0, T);
                                ex.hidden.copy_from_slice(&tape.l[l].y);
                            }
                        }
                    });
                }
            });
            let proto = prototypes(m, pool, threads, pairs.as_deref());
            let gates = train_gates(
                m,
                pool,
                threads,
                &owners,
                &proto,
                cost,
                bias.as_deref(),
                fit_lanes,
                gate_limit,
            );
            let layer = &mut model.layers[l];
            let lin = if mlp { &mut layer.m2 } else { &mut layer.ao };
            install(lin, d, &owners, &proto, &gates);
            if local_stages {
                eprintln!(
                    "layer {} {} installed {} local gates",
                    l + 1,
                    if mlp { "mlp" } else { "attention" },
                    gates.len()
                );
                continue;
            }
            // Applying these trained constant-value lanes is exactly equivalent to
            // evaluating both full output matrices, including the threshold tie.
            let changed = std::thread::scope(|sc| {
                let mut jobs = vec![];
                for part in pool.chunks_mut(chunk) {
                    let lin = &*lin;
                    let gates = &gates;
                    jobs.push(sc.spawn(move || {
                        let mut changed = 0;
                        for ex in part {
                            for (x, h) in
                                ex.state.chunks_exact_mut(w).zip(ex.hidden.chunks_exact(w))
                            {
                                for &(b, up, r) in gates {
                                    if bit(x, b) != up
                                        && h.iter()
                                            .zip(lin.b.row(d + b))
                                            .map(|(a, b)| (a ^ b).count_ones() as usize)
                                            .sum::<usize>()
                                            <= r
                                    {
                                        x[b / 64] ^= 1 << (b % 64);
                                        changed += 1;
                                    }
                                }
                            }
                        }
                        changed
                    }));
                }
                jobs.into_iter().map(|j| j.join().unwrap()).sum::<u64>()
            });
            eprintln!(
                "layer {} {} installed {} gates, changed {changed} residual bits",
                l + 1,
                if mlp { "mlp" } else { "attention" },
                gates.len()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BitT;

    #[test]
    fn fitted_radius_matches_the_dense_value_and_gate_rows() {
        let mut rng = Rng(2319);
        let d = 128;
        let mut lin = Lin {
            b: BitT::new(2 * d, 2, &mut rng),
            th: vec![0; 2 * d],
            wnd: 4,
            sh: 0,
            xin: 2,
        };
        let owners: Vec<_> = (0..d).map(|i| (i % 2) as u8).collect();
        let proto = [rng.next(), rng.next(), rng.next(), rng.next()];
        let gates = [
            (0, true, 65),
            (63, false, 62),
            (126, false, 63),
            (127, true, 64),
        ];
        install(&mut lin, d, &owners, &proto, &gates);
        for _ in 0..512 {
            let input = [rng.next(), rng.next()];
            let mut out = [0; 4];
            lin.apply(&input, &mut out, &mut [0; 4]);
            for i in 0..d {
                let wanted = gates.iter().find(|g| g.0 == i).is_some_and(|&(_, up, r)| {
                    let j = usize::from(owners[i]);
                    let h = (input[0] ^ proto[2 * j]).count_ones()
                        + (input[1] ^ proto[2 * j + 1]).count_ones();
                    (if up { h as usize } else { d - h as usize }) <= r
                });
                assert_eq!(bit(&out[2..], i), wanted);
                if wanted {
                    assert_eq!(
                        bit(&out[..2], i),
                        gates.iter().find(|g| g.0 == i).unwrap().1
                    );
                }
            }
        }
    }

    #[test]
    fn tiled_projections_preserve_outputs_and_backward_windows() {
        let mut rng = Rng(51239);
        let wi = 16;
        let rows = 192;
        let lin = Lin {
            b: BitT::new(rows, wi, &mut rng),
            th: (0..rows).map(|i| i as i32 - 100).collect(),
            wnd: 21,
            sh: 0,
            xin: wi,
        };
        let inputs: Vec<_> = (0..T * wi).map(|_| rng.next()).collect();
        for n in [1, 3, 4, 17, T] {
            let stride = rows / 64;
            let mut out = vec![0; n * stride];
            let mut win = out.clone();
            lin.apply_window(&inputs[..n * wi], &mut out, &mut win);
            for p in 0..n {
                let (mut y, mut z) = (vec![0; stride], vec![0; stride]);
                lin.apply(&inputs[p * wi..(p + 1) * wi], &mut y, &mut z);
                assert_eq!(y, out[p * stride..(p + 1) * stride]);
                assert_eq!(z, win[p * stride..(p + 1) * stride]);
            }
        }
    }
}
