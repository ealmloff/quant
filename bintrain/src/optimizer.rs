//! Discrete trust-region experiments derived from matrix optimizers.
//! Model weights remain bits. Preconditioners and polynomial arithmetic are integers.
use crate::BitT;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq)]
enum Geometry {
    Quota,
    Balanced,
    Kron,
    KronBalanced,
    Prox,
    Radius,
    Polar,
    Frequency,
}

#[derive(Default)]
struct Metric {
    rows: Vec<u64>,
    columns: Vec<u64>,
    radius: Radius,
    flip_rate: Vec<u16>,
}

// Executed updates satisfy (delta w)^2 = 4 F, so a Q15 flip frequency
// suffices for their second moment. Use a floor of 1/64 in the score.
const RATE_ONE: u16 = 1 << 15;
fn frequency_scores(votes: &[i32], rate: &[u16]) -> Vec<i64> {
    static SCALES: std::sync::OnceLock<Vec<i64>> = std::sync::OnceLock::new();
    let scale = SCALES.get_or_init(|| {
        (0..=RATE_ONE)
            .map(|p| {
                let root = ((u64::from(p) + u64::from(RATE_ONE / 64)) << 16).isqrt();
                ((1u64 << 32) / root) as i64
            })
            .collect()
    });
    votes
        .iter()
        .zip(rate)
        .map(|(&m, &p)| i64::from(m) * scale[usize::from(p)])
        .collect()
}

fn record_flips(rate: &mut [u16], selected: &[usize], shift: u32) {
    let period = 1u16 << shift;
    for p in rate.iter_mut() {
        *p -= p.div_ceil(period);
    }
    for &i in selected {
        rate[i] += RATE_ONE / period;
    }
}

/// NAMO-inspired squared norm ratio. The Q16 sample mass and gradient energy
/// have the same leaky-sum convention as the integer momentum buffer.
#[derive(Default)]
struct Radius {
    mass: u64,
    energy: u128,
    momentum_energy: u128,
}

impl Radius {
    fn observe(&mut self, votes: &[i32], previous: &[i32], decay: u32) {
        let mut batch_energy = 0;
        self.momentum_energy = 0;
        for (&m, &before) in votes.iter().zip(previous) {
            let g = i64::from(m.wrapping_sub(before - (before >> decay)));
            batch_energy += (g * g) as u128;
            self.momentum_energy += (i64::from(m) * i64::from(m)) as u128;
        }
        self.energy = self.energy - (self.energy >> decay) + batch_energy;
        self.mass = self.mass - (self.mass >> decay) + (1 << 16);
    }

    fn budget(&self, maximum: usize, gain: usize) -> usize {
        if self.energy == 0 {
            return 0;
        }
        // Keep room for both the fixed-point numerator and the Q16 mass.
        let shift = self
            .energy
            .max(self.momentum_energy)
            .ilog2()
            .saturating_sub(76);
        let numerator = (self.momentum_energy >> shift) * (1 << 32) * gain as u128;
        let denominator = u128::from(self.mass) * (self.energy >> shift).max(1);
        let fraction = (numerator / denominator).min(1 << 16);
        ((maximum as u128 * fraction + (1 << 15)) >> 16) as usize
    }
}

pub struct Optimizer {
    geometry: Geometry,
    scope: String,
    keep: bool,
    balance: usize,
    second_decay: u32,
    tile: usize,
    proximal_penalty: i64,
    radius_gain: usize,
    metrics: Vec<Metric>,
}

impl Optimizer {
    pub fn new(args: &HashMap<String, String>, tensors: usize) -> Option<Self> {
        let geometry = match args.get("opt").map(String::as_str).unwrap_or("rank") {
            "rank" => return None,
            "quota" => Geometry::Quota,
            "balanced" => Geometry::Balanced,
            "kron" => Geometry::Kron,
            "kron_balanced" => Geometry::KronBalanced,
            "prox" => Geometry::Prox,
            "radius" => Geometry::Radius,
            "polar" => Geometry::Polar,
            "frequency" => Geometry::Frequency,
            _ => panic!(
                "opt must be rank, quota, balanced, kron, kron_balanced, prox, radius, polar, or frequency"
            ),
        };
        let scope = args.get("opt_scope").cloned().unwrap_or("hidden".into());
        assert!(["hidden", "blocks", "readout", "all"].contains(&scope.as_str()));
        let number = |key: &str, default: usize| {
            args.get(key)
                .map_or(default, |s| s.parse().expect("invalid optimizer option"))
        };
        let second_decay = number("opt_second", 6);
        let balance = number("opt_balance", 1);
        let tile = number("opt_tile", 16);
        let keep = number("opt_keep", usize::from(geometry == Geometry::Radius));
        let radius_gain = number("opt_gain", 1);
        assert!((1..=256).contains(&radius_gain));
        assert!(
            geometry != Geometry::Radius || keep == 1,
            "the adaptive radius requires persistent momentum"
        );
        let proximal_penalty = number("opt_prox", 16);
        assert!(second_decay <= 16 && (1..=64).contains(&balance));
        assert!(geometry != Geometry::Frequency || second_decay <= 15);
        assert!((2..=64).contains(&tile) && keep <= 1);
        assert!(proximal_penalty <= 65536);
        Some(Self {
            geometry,
            scope,
            keep: keep == 1,
            balance,
            second_decay: second_decay as u32,
            tile,
            proximal_penalty: proximal_penalty as i64,
            radius_gain,
            metrics: (0..tensors).map(|_| Metric::default()).collect(),
        })
    }

    pub fn applies(&self, id: usize) -> bool {
        match self.scope.as_str() {
            "all" => true,
            "blocks" => (3..3 + 9 * crate::L).contains(&id),
            "readout" => id == 3 + 9 * crate::L,
            _ => id >= 3,
        }
    }

    pub fn needs_metric(&self) -> bool {
        matches!(
            self.geometry,
            Geometry::Kron | Geometry::KronBalanced | Geometry::Prox | Geometry::Radius
        )
    }

    /// Recover the fresh batch gradient from the decayed accumulator before any flips.
    pub fn observe(
        &mut self,
        id: usize,
        votes: &[i32],
        previous: &[i32],
        decay: u32,
        columns: usize,
    ) {
        let metric = &mut self.metrics[id];
        if self.geometry == Geometry::Radius {
            metric.radius.observe(votes, previous, decay);
            return;
        }
        let rows = votes.len() / columns;
        metric.rows.resize(rows, 0);
        metric.columns.resize(columns, 0);
        let mut row_squares = vec![0u128; rows];
        let mut column_squares = vec![0u128; columns];
        for ((sum, now), before) in row_squares
            .iter_mut()
            .zip(votes.chunks_exact(columns))
            .zip(previous.chunks_exact(columns))
        {
            for ((column_sum, &m), &old) in column_squares.iter_mut().zip(now).zip(before) {
                let gradient = i64::from(m.wrapping_sub(old - (old >> decay)));
                let square = (gradient * gradient) as u128;
                *sum += square;
                *column_sum += square;
            }
        }
        for (out, sum) in metric.rows.iter_mut().zip(row_squares) {
            *out = ema(*out, (sum / columns as u128) as u64, self.second_decay);
        }
        for (out, sum) in metric.columns.iter_mut().zip(column_squares) {
            *out = ema(*out, (sum / rows as u128) as u64, self.second_decay);
        }
    }

    pub fn update(
        &mut self,
        id: usize,
        bits: &mut BitT,
        votes: &mut [i32],
        budget: usize,
    ) -> usize {
        assert!(
            bits.m.is_empty(),
            "experimental matrix optimizers require binary weights"
        );
        let columns = bits.nb();
        let budget = if self.geometry == Geometry::Radius {
            self.metrics[id].radius.budget(budget, self.radius_gain)
        } else {
            budget
        };
        if budget == 0 {
            return 0;
        }
        let direction = match self.geometry {
            Geometry::Frequency => {
                let rate = &mut self.metrics[id].flip_rate;
                rate.resize(votes.len(), 0);
                frequency_scores(votes, rate)
            }
            Geometry::Polar => polar(votes, bits.rows, columns, self.tile),
            Geometry::Kron | Geometry::KronBalanced | Geometry::Prox => {
                let metric = &self.metrics[id];
                let row_scale: Vec<_> = metric
                    .rows
                    .iter()
                    .map(|v| v.isqrt().isqrt().max(1))
                    .collect();
                let column_scale: Vec<_> = metric
                    .columns
                    .iter()
                    .map(|v| v.isqrt().isqrt().max(1))
                    .collect();
                votes
                    .iter()
                    .enumerate()
                    .map(|(i, &m)| {
                        let curvature = (row_scale[i / columns] * column_scale[i % columns]) as i64;
                        if self.geometry == Geometry::Prox {
                            i64::from(m) - i64::from(bits.s[i]) * curvature * self.proximal_penalty
                        } else {
                            i64::from(m) * 65536 / curvature
                        }
                    })
                    .collect()
            }
            _ => votes.iter().map(|&v| i64::from(v)).collect(),
        };
        let balanced = matches!(self.geometry, Geometry::Balanced | Geometry::KronBalanced);
        let selected = select(
            &direction,
            votes,
            &bits.s,
            columns,
            budget,
            balanced.then_some(self.balance),
        );
        if self.geometry == Geometry::Frequency {
            record_flips(
                &mut self.metrics[id].flip_rate,
                &selected,
                self.second_decay,
            );
        }
        for &i in &selected {
            bits.flip(i);
            if !self.keep {
                votes[i] = 0;
            }
        }
        selected.len()
    }
}

fn ema(before: u64, sample: u64, decay: u32) -> u64 {
    if sample >= before {
        before + ((sample - before) >> decay)
    } else {
        before - ((before - sample) >> decay)
    }
}

/// Exact top-k for quota geometry. For degree constraints, greedily admit the
/// highest scoring candidates from a 16*k shortlist, with deterministic ties.
fn select(
    direction: &[i64],
    votes: &[i32],
    signs: &[i8],
    columns: usize,
    budget: usize,
    balance: Option<usize>,
) -> Vec<usize> {
    let mut candidates: Vec<_> = direction
        .iter()
        .zip(votes)
        .zip(signs)
        .enumerate()
        .filter_map(|(i, ((&d, &m), &w))| {
            let score = d * i64::from(w);
            (score > 0 && i64::from(m) * i64::from(w) > 0).then_some((score, i))
        })
        .collect();
    let order = |a: &(i64, usize), b: &(i64, usize)| b.0.cmp(&a.0).then(a.1.cmp(&b.1));
    let limit = budget.saturating_mul(if balance.is_some() { 16 } else { 1 });
    if candidates.len() > limit {
        candidates.select_nth_unstable_by(limit, order);
        candidates.truncate(limit);
    }
    let Some(balance) = balance else {
        return candidates.into_iter().map(|(_, i)| i).collect();
    };
    candidates.sort_unstable_by(order);
    let rows = signs.len() / columns;
    let row_cap = budget.div_ceil(rows) * balance;
    let column_cap = budget.div_ceil(columns) * balance;
    let mut row_counts = vec![0; rows];
    let mut column_counts = vec![0; columns];
    let mut selected = Vec::with_capacity(budget);
    for (_, i) in candidates {
        let (row, column) = (i / columns, i % columns);
        if selected.len() == budget {
            break;
        }
        if row_counts[row] < row_cap && column_counts[column] < column_cap {
            row_counts[row] += 1;
            column_counts[column] += 1;
            selected.push(i);
        }
    }
    selected
}

const Q: i64 = 1 << 15;

/// Blockwise Muon polynomial in Q15 fixed point. Tiles bound CPU cost, so this
/// approximates each tile's polar direction rather than the whole matrix's.
fn polar(votes: &[i32], rows: usize, columns: usize, tile: usize) -> Vec<i64> {
    let mut output = vec![0; votes.len()];
    for row0 in (0..rows).step_by(tile) {
        for column0 in (0..columns).step_by(tile) {
            let (nr, nc) = ((rows - row0).min(tile), (columns - column0).min(tile));
            let mut x: Vec<_> = (0..nr)
                .flat_map(|r| {
                    (0..nc).map(move |c| i64::from(votes[(row0 + r) * columns + column0 + c]))
                })
                .collect();
            let squared_norm = x.iter().map(|&v| (v * v) as u128).sum::<u128>();
            let floor_norm = squared_norm.isqrt();
            let norm =
                (floor_norm + u128::from(floor_norm * floor_norm < squared_norm)).max(1) as i64;
            for v in &mut x {
                *v = *v * Q / norm;
            }
            for _ in 0..5 {
                let mut gram = vec![0; nr * nr];
                for r in 0..nr {
                    for s in 0..nr {
                        gram[r * nr + s] =
                            (0..nc).map(|c| x[r * nc + c] * x[s * nc + c]).sum::<i64>() / Q;
                    }
                }
                let mut polynomial = vec![0; nr * nr];
                for r in 0..nr {
                    for s in 0..nr {
                        let square = (0..nr)
                            .map(|j| gram[r * nr + j] * gram[j * nr + s])
                            .sum::<i64>()
                            / Q;
                        polynomial[r * nr + s] = (-156467 * gram[r * nr + s] + 66568 * square) / Q;
                    }
                }
                let mut next = vec![0; nr * nc];
                for r in 0..nr {
                    for c in 0..nc {
                        let mixed = (0..nr)
                            .map(|j| polynomial[r * nr + j] * x[j * nc + c])
                            .sum::<i64>();
                        next[r * nc + c] = (112869 * x[r * nc + c] + mixed) / Q;
                    }
                }
                x = next;
            }
            for r in 0..nr {
                output[(row0 + r) * columns + column0..(row0 + r) * columns + column0 + nc]
                    .copy_from_slice(&x[r * nc..(r + 1) * nc]);
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_moment_of_executed_flips_discounts_frequently_moved_bits() {
        let mut rate = [0; 3];
        record_flips(&mut rate, &[1], 6);
        assert_eq!(rate, [0, 512, 0]);
        let direction = frequency_scores(&[20, 21, -15], &rate);
        assert_eq!(
            select(&direction, &[20, 21, -15], &[1, 1, -1], 3, 1, None),
            [0]
        );
        record_flips(&mut rate, &[2], 6);
        assert_eq!(rate, [0, 504, 512]);
        for _ in 0..1000 {
            record_flips(&mut rate, &[1], 6);
        }
        assert!((RATE_ONE - 64..=RATE_ONE).contains(&rate[1]));
        assert_eq!(rate[2], 0);
    }

    #[test]
    fn quota_solves_the_binary_linear_oracle() {
        let signs = [1, -1, 1, -1, 1, 1];
        let votes = [8, -7, -20, 3, 5, 5];
        let direction: Vec<_> = votes.iter().map(|&v| i64::from(v)).collect();
        for budget in 1..=6 {
            let chosen = select(&direction, &votes, &signs, 3, budget, None);
            let gain: i64 = chosen
                .iter()
                .map(|&i| 2 * direction[i] * i64::from(signs[i]))
                .sum();
            let optimal = (0u32..64)
                .filter(|m| m.count_ones() as usize <= budget)
                .map(|m| {
                    (0..6)
                        .filter(|i| m & (1 << i) != 0)
                        .map(|i| 2 * direction[i] * i64::from(signs[i]))
                        .sum::<i64>()
                })
                .max()
                .unwrap();
            assert_eq!(gain, optimal);
        }
    }

    #[test]
    fn balanced_flips_respect_degrees_and_descent_sign() {
        let signs = [1; 64];
        let votes: Vec<_> = (0..64).map(|i| 100 - i).collect();
        let direction: Vec<_> = votes.iter().map(|&v| i64::from(v)).collect();
        let chosen = select(&direction, &votes, &signs, 8, 8, Some(1));
        assert_eq!(chosen.len(), 8);
        for row in 0..8 {
            assert_eq!(chosen.iter().filter(|&&i| i / 8 == row).count(), 1);
        }
        for column in 0..8 {
            assert_eq!(chosen.iter().filter(|&&i| i % 8 == column).count(), 1);
        }
    }

    #[test]
    fn fresh_gradient_recovery_and_factor_moments_match_scalar() {
        let mut args = HashMap::new();
        args.insert("opt".into(), "kron".into());
        args.insert("opt_second".into(), "0".into());
        let mut optimizer = Optimizer::new(&args, 1).unwrap();
        let previous = [40, -80, 120, -160];
        let votes = [32, -57, 88, -116]; // fresh gradient = [2, 3, -2, 4]
        optimizer.observe(0, &votes, &previous, 2, 2);
        assert_eq!(optimizer.metrics[0].rows, [6, 10]);
        assert_eq!(optimizer.metrics[0].columns, [4, 12]);
    }

    #[test]
    fn polar_preserves_zero_and_diagonal_structure() {
        assert_eq!(polar(&[0; 64], 8, 8, 8), vec![0; 64]);
        let mut diagonal = vec![0; 64];
        for i in 0..8 {
            diagonal[i * 8 + i] = if i % 2 == 0 { 100 } else { -200 };
        }
        let output = polar(&diagonal, 8, 8, 8);
        for i in 0..64 {
            assert_eq!(output[i].signum(), i64::from(diagonal[i]).signum());
            assert!(output[i].abs() < 2 * Q);
        }
    }

    #[test]
    fn polar_handles_small_and_extreme_integer_gradients() {
        for magnitude in [1, 3, i32::MAX] {
            let votes = [magnitude, magnitude, 0, 0];
            let output = polar(&votes, 2, 2, 2);
            assert!(output.iter().all(|v| v.abs() < 2 * Q));
            assert!(output[0] > 0 && output[1] > 0);
            assert_eq!(&output[2..], &[0, 0]);
        }
    }

    #[test]
    fn norm_ratio_converts_step_scale_to_squared_hamming_radius() {
        let mut metric = Radius::default();
        metric.observe(&[100, -100], &[0; 2], 1);
        assert_eq!(metric.budget(90, 1), 90);
        // M=G_1/2+G_2 and G_2=-G_1. Squared debiased norm ratio is 1/9.
        metric.observe(&[-50, 50], &[100, -100], 1);
        assert_eq!(metric.budget(90, 1), 10);
        assert_eq!(metric.budget(90, 4), 40);
        assert_eq!(Radius::default().budget(90, 1), 0);
    }

    #[test]
    fn fixed_point_polar_matches_the_float_polynomial() {
        let (rows, columns) = (5, 7);
        let mut rng = crate::Rng(472);
        let votes: Vec<i32> = (0..rows * columns)
            .map(|_| (rng.next() % 2001) as i32 - 1000)
            .collect();
        let actual = polar(&votes, rows, columns, 8);
        let mut x: Vec<f64> = votes.iter().map(|&v| f64::from(v)).collect();
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        for value in &mut x {
            *value /= norm;
        }
        for _ in 0..5 {
            let mut gram = vec![0.0; rows * rows];
            for r in 0..rows {
                for s in 0..rows {
                    gram[r * rows + s] = (0..columns)
                        .map(|c| x[r * columns + c] * x[s * columns + c])
                        .sum();
                }
            }
            let mut polynomial = vec![0.0; rows * rows];
            for r in 0..rows {
                for s in 0..rows {
                    let square: f64 = (0..rows)
                        .map(|j| gram[r * rows + j] * gram[j * rows + s])
                        .sum();
                    polynomial[r * rows + s] = -4.775 * gram[r * rows + s] + 2.0315 * square;
                }
            }
            x = (0..rows * columns)
                .map(|i| {
                    3.4445 * x[i]
                        + (0..rows)
                            .map(|j| {
                                polynomial[(i / columns) * rows + j] * x[j * columns + i % columns]
                            })
                            .sum::<f64>()
                })
                .collect();
        }
        for (fixed, reference) in actual.into_iter().zip(x) {
            assert!((fixed as f64 / Q as f64 - reference).abs() < 0.01);
        }
    }

    #[test]
    fn proximal_penalty_can_reject_every_flip() {
        let mut args = HashMap::from([
            ("opt".into(), "prox".into()),
            ("opt_second".into(), "0".into()),
            ("opt_prox".into(), "100".into()),
        ]);
        args.insert("opt_scope".into(), "all".into());
        let mut optimizer = Optimizer::new(&args, 1).unwrap();
        let mut bits = BitT::new(1, 1, &mut crate::Rng(12));
        let original = bits.w.clone();
        let mut votes: Vec<_> = bits.s.iter().map(|&s| i32::from(s) * 4).collect();
        optimizer.observe(0, &votes, &[0; 64], 6, 64);
        assert_eq!(optimizer.update(0, &mut bits, &mut votes, 64), 0);
        assert_eq!(bits.w, original);
    }
}
