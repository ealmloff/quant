//! Stagewise binary classifiers on causal suffixes. Excitatory and inhibitory
//! membership tests use either four Bloom-filter bits or eight parallel XOR
//! constraints. Integer branch votes feed the terminal probability readout.
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::{
    env, fs,
    io::{Read, Write},
    time::Instant,
};

const T: usize = 32;
const MAX_DEPTH: usize = 24;
#[path = "suffix/tree.rs"]
mod tree;
const SCALE: f64 = 4.0;
const LIMIT: i16 = 200;
#[path = "suffix/flat.rs"]
mod flat;
#[path = "suffix/sample.rs"]
mod sample;
type Logits = [i16; MAX_DEPTH];
type Tree = Vec<Vec<(u8, bool)>>;

fn paths(vocab: &[u8]) -> Tree {
    fn build(mut chars: Vec<(u16, u8)>, next: &mut u8, tree: &mut Tree) {
        if chars.len() < 2 {
            return;
        }
        let bit = 1 << (chars[0].0 ^ chars.last().unwrap().0).ilog2();
        let split = chars.partition_point(|(v, _)| v & bit == 0);
        let right = chars.split_off(split);
        let id = *next;
        *next += 1;
        for &(side, members) in &[(false, &chars), (true, &right)] {
            for &(_, c) in members {
                tree[c as usize].push((id, side));
            }
        }
        build(chars, next, tree);
        build(right, next, tree);
    }
    let mut tree = vec![Vec::new(); 256];
    let mut keys: Vec<_> = vocab
        .iter()
        .map(|&c| {
            (
                u16::from(c.to_ascii_lowercase()) * 2 + u16::from(c.is_ascii_uppercase()),
                c,
            )
        })
        .collect();
    keys.sort_unstable();
    build(keys, &mut 0, &mut tree);
    assert!(tree.iter().all(|p| p.len() <= MAX_DEPTH));
    tree
}

#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Default)]
struct Identity(u64);
impl Hasher for Identity {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("keys are mixed u64s")
    }
}

#[derive(Default)]
struct Bank(Vec<u8>, Option<u64>);

impl Bank {
    fn new(keys: usize, bits: usize) -> Self {
        Self(vec![0; (keys * bits).div_ceil(64) * 8], None)
    }
    #[inline]
    fn locations(&self, key: u64) -> [usize; 4] {
        let step = key.rotate_left(29) | 1;
        std::array::from_fn(|i| {
            let h = key.wrapping_add((i as u64).wrapping_mul(step));
            ((u128::from(h) * (self.0.len() * 8) as u128) >> 64) as usize
        })
    }
    fn set(&mut self, key: u64) {
        for pos in self.locations(key) {
            self.0[pos / 8] |= 1 << (pos % 8);
        }
    }
    #[inline]
    fn fires(&self, key: u64) -> bool {
        if let Some(seed) = self.1 {
            let h = mix(key.wrapping_add(seed));
            return self.parity(h);
        }
        !self.0.is_empty()
            && self
                .locations(key)
                .into_iter()
                .all(|p| self.0[p / 8] >> (p % 8) & 1 != 0)
    }
    #[inline]
    fn parity(&self, h: u64) -> bool {
        let [a, b, c] = Self::slots(h, self.0.len() / 3);
        self.0[a] ^ self.0[b] ^ self.0[c] == h as u8
    }
    fn slots(h: u64, block: usize) -> [usize; 3] {
        std::array::from_fn(|i| {
            i * block + (((h.rotate_left(21 * i as u32) >> 32) * block as u64) >> 32) as usize
        })
    }
    fn fit(keys: Vec<u64>, bits: usize) -> Self {
        if keys.is_empty() {
            return Self::default();
        }
        if bits != 0 {
            let mut b = Bank::new(keys.len(), bits);
            for k in keys {
                b.set(k);
            }
            return b;
        }
        // Static xor filter. Each of the 8 planes solves independent parity
        // constraints on binary synapses. Peel leaves, then assign in reverse.
        let mut words = (keys.len() * 125 / 100 + 32).div_ceil(8);
        for seed in 1u64.. {
            if seed % 16 == 0 {
                words += words.div_ceil(16);
            }
            let n = words * 8;
            let third = n / 3;
            let mut vertices = vec![(0u32, 0u64); n];
            for &k in &keys {
                let h = mix(k.wrapping_add(seed));
                for i in Self::slots(h, third) {
                    vertices[i].0 += 1;
                    vertices[i].1 ^= h;
                }
            }
            let mut queue: Vec<_> = (0..n).filter(|&i| vertices[i].0 == 1).collect();
            let mut stack = Vec::with_capacity(keys.len());
            while let Some(i) = queue.pop() {
                let (degree, h) = vertices[i];
                if degree != 1 {
                    continue;
                }
                stack.push((i, h));
                for j in Self::slots(h, third) {
                    vertices[j].0 -= 1;
                    vertices[j].1 ^= h;
                    if vertices[j].0 == 1 {
                        queue.push(j);
                    }
                }
            }
            if stack.len() != keys.len() {
                continue;
            }
            let mut b = Bank(vec![0; words * 8], Some(seed));
            for (i, h) in stack.into_iter().rev() {
                let fp = Self::slots(h, third)
                    .into_iter()
                    .fold(h as u8, |acc, j| acc ^ b.0[j]);
                b.0[i] ^= fp;
            }
            return b;
        }
        unreachable!()
    }
}

struct Layer {
    order: u8,
    fold: bool,
    gain: u8,
    pos: Bank,
    neg: Bank,
}
impl Layer {
    #[inline]
    fn context(&self, preceding: &[u8]) -> Option<u64> {
        let family = self.order / 16;
        let order = (self.order % 16) as usize;
        let split = preceding.len().checked_sub(order)?;
        let tail = &preceding[split..];
        let mut h: u64 = 1;
        if family > 0 {
            // A gap generalizes a suffix to new spellings. Case state and
            // word-boundary cues generalize independently of exact letters.
            let prefix = &preceding[..split];
            h = match family {
                1 | 2 => {
                    u64::from(
                        prefix
                            .iter()
                            .rev()
                            .nth(family as usize)?
                            .to_ascii_lowercase(),
                    ) + 1
                }
                3 => {
                    let word = preceding.rsplit(|b| !b.is_ascii_alphabetic()).next()?;
                    1 + word.len() as u64 * 4
                        + u64::from(word.first().is_some_and(u8::is_ascii_uppercase)) * 2
                        + u64::from(tail.last().is_some_and(u8::is_ascii_uppercase))
                }
                4 => {
                    let mut words = prefix
                        .rsplit(|b| !b.is_ascii_alphabetic())
                        .filter(|w| !w.is_empty());
                    let word = words.next()?;
                    word.iter()
                        .rev()
                        .take(3)
                        .fold(1u64, |h, c| h * 257 + u64::from(c.to_ascii_lowercase()))
                }
                _ => unreachable!(),
            };
        }
        for &c in tail {
            let b = if self.fold { c.to_ascii_lowercase() } else { c };
            h = h.wrapping_mul(257).wrapping_add(u64::from(b) + 1);
        }
        Some(h.wrapping_mul(0x9e3779b97f4a7c15))
    }
    #[inline]
    fn vote(&self, key: u64) -> i16 {
        i16::from(self.gain) * (i16::from(self.pos.fires(key)) - i16::from(self.neg.fires(key)))
    }
}

fn nll(x: i16, right: bool) -> f64 {
    let margin = f64::from(if right { x } else { -x }) / SCALE;
    (-margin).exp().ln_1p()
}

pub struct Model {
    plan: Vec<Group>,
    flat: bool,
    pub vocab: Vec<u8>,
    tree: Tree,
    layers: Vec<Layer>,
}
#[derive(Default)]
struct Group {
    seed: Option<u64>,
    members: Vec<(usize, bool)>,
}
impl Model {
    fn compile(&mut self) {
        let mut groups = std::collections::BTreeMap::new();
        for (i, l) in self.layers.iter().enumerate() {
            for (neg, b) in [(false, &l.pos), (true, &l.neg)] {
                if !b.0.is_empty() {
                    groups
                        .entry((l.order, l.fold, b.1))
                        .or_insert_with(Vec::new)
                        .push((i, neg));
                }
            }
        }
        self.plan = groups
            .into_iter()
            .map(|((_, _, seed), members)| Group { seed, members })
            .collect();
    }
    /// Full distribution from the same binary gates used by target scoring.
    /// Real-valued probabilities first appear in the terminal readout.
    pub fn distribution(&self, context: &[u8], out: &mut [f64]) {
        if self.flat {
            let x = flat::scores(self, context);
            let best = *x.iter().max().unwrap();
            for (p, v) in out.iter_mut().zip(x) {
                *p = (f64::from(v - best) / SCALE).exp();
            }
            let sum: f64 = out.iter().sum();
            for p in out {
                *p /= sum;
            }
            return;
        }
        let nodes = self.vocab.len() - 1;
        let mut votes = [0i16; 256];
        let mut keys = [0u64; 256];
        for group in &self.plan {
            let Some(h) = self.layers[group.members[0].0].context(context) else {
                continue;
            };
            for (i, k) in keys[..nodes].iter_mut().enumerate() {
                *k = mix(h ^ i as u64);
            }
            if let Some(seed) = group.seed {
                for k in &mut keys[..nodes] {
                    *k = mix(k.wrapping_add(seed));
                }
            }
            for &(id, negative) in &group.members {
                let l = &self.layers[id];
                let (bank, gain) = if negative {
                    (&l.neg, -i16::from(l.gain))
                } else {
                    (&l.pos, i16::from(l.gain))
                };
                if group.seed.is_some() {
                    for (v, &k) in votes[..nodes].iter_mut().zip(&keys) {
                        *v += i16::from(bank.parity(k)) * gain;
                    }
                } else {
                    for (v, &k) in votes[..nodes].iter_mut().zip(&keys) {
                        *v += i16::from(bank.fires(k)) * gain;
                    }
                }
            }
        }
        let mut probs = [[0.0; 2]; 256];
        for i in 0..nodes {
            let p = 1.0 / (1.0 + (-f64::from(votes[i]) / SCALE).exp());
            probs[i] = [1.0 - p, p];
        }
        for (&c, v) in self.vocab.iter().zip(out) {
            *v = self.tree[c as usize]
                .iter()
                .map(|&(n, b)| probs[n as usize][b as usize])
                .product();
        }
    }
    fn score(&self, data: &[u8], starts: &[usize]) -> f64 {
        let mut total = 0.0;
        for &s in starts {
            let window = &data[s..s + T + 1];
            for j in 1..=T {
                if self.flat {
                    let x = flat::scores(self, &window[..j]);
                    total += flat::loss(&x, self.vocab.binary_search(&window[j]).unwrap());
                    continue;
                }
                let path = &self.tree[window[j] as usize];
                assert!(!path.is_empty(), "unknown target");
                let mut logits = Logits::default();
                for layer in &self.layers {
                    if let Some(h) = layer.context(&window[..j]) {
                        for (i, &(node, _)) in path.iter().enumerate() {
                            logits[i] += layer.vote(mix(h ^ u64::from(node)));
                        }
                    }
                }
                total += path
                    .iter()
                    .zip(logits)
                    .map(|(&(_, r), x)| nll(x, r))
                    .sum::<f64>();
            }
        }
        total / (T * starts.len()) as f64
    }
    fn save(&self, name: &str) {
        let mut f = std::io::BufWriter::new(fs::File::create(name).unwrap());
        f.write_all(if self.flat { b"SF03" } else { b"SG03" })
            .unwrap();
        f.write_all(&[self.vocab.len() as u8, self.layers.len() as u8])
            .unwrap();
        f.write_all(&self.vocab).unwrap();
        for &c in &self.vocab {
            let path = &self.tree[c as usize];
            f.write_all(&[path.len() as u8]).unwrap();
            for &(node, bit) in path {
                f.write_all(&[node, bit as u8]).unwrap();
            }
        }
        for l in &self.layers {
            f.write_all(&[l.order, l.fold as u8, l.gain]).unwrap();
            for b in [&l.pos, &l.neg] {
                f.write_all(&b.1.unwrap_or(0).to_le_bytes()).unwrap();
                f.write_all(&((b.0.len() / 8) as u32).to_le_bytes())
                    .unwrap();
                f.write_all(&b.0).unwrap();
            }
        }
        f.flush().unwrap();
    }
    pub fn load(name: &str) -> Self {
        let bytes = fs::read(name).unwrap();
        let mut data = &bytes[..];
        fn take<const N: usize>(d: &mut &[u8]) -> [u8; N] {
            let mut a = [0; N];
            d.read_exact(&mut a).unwrap();
            a
        }
        let magic = take::<4>(&mut data);
        assert!([*b"SG02", *b"SF02", *b"SG03", *b"SF03"].contains(&magic));
        let [v, n] = take(&mut data);
        let mut vocab = vec![0; v as usize];
        data.read_exact(&mut vocab).unwrap();
        let tree = if magic[3] == b'3' {
            let mut codes = vec![vec![]; 256];
            for &c in &vocab {
                let [depth] = take(&mut data);
                assert!(usize::from(depth) <= MAX_DEPTH);
                codes[c as usize] = (0..depth)
                    .map(|_| {
                        let [n, b] = take(&mut data);
                        (n, b != 0)
                    })
                    .collect();
            }
            codes
        } else {
            paths(&vocab)
        };
        let mut layers = Vec::new();
        for _ in 0..n {
            let [order, fold, gain] = take(&mut data);
            let mut bank = || {
                let seed = u64::from_le_bytes(take(&mut data));
                let words = u32::from_le_bytes(take(&mut data));
                let (cells, rest) = data.split_at(words as usize * 8);
                data = rest;
                Bank(cells.to_vec(), (seed != 0).then_some(seed))
            };
            layers.push(Layer {
                order,
                fold: fold != 0,
                gain,
                pos: bank(),
                neg: bank(),
            });
        }
        assert!(data.is_empty());
        let mut model = Self {
            plan: vec![],
            flat: magic[1] == b'F',
            tree,
            vocab,
            layers,
        };
        model.compile();
        model
    }
}

fn fit_layer(
    train: &[u8],
    tree: &Tree,
    logits: &mut [Logits],
    mut layer: Layer,
    cost: f64,
    bits: usize,
) -> Layer {
    let g = i16::from(layer.gain);
    // Savings from a single signed binary vote, in 1/1024 nats.
    let gains: Vec<[[i32; 2]; 2]> = (-LIMIT..=LIMIT)
        .map(|x| {
            std::array::from_fn(|r| {
                std::array::from_fn(|dir| {
                    let z = if dir == 0 { g } else { -g };
                    (1024.0 * (nll(x, r != 0) - nll(x + z, r != 0))).round() as i32
                })
            })
        })
        .collect();
    let mut stats: HashMap<u64, [i64; 2], BuildHasherDefault<Identity>> = HashMap::default();
    for (p, (window, cache)) in train.windows(2).zip(logits.iter()).enumerate() {
        let Some(h) = layer.context(&train[p - p % T..=p]) else {
            continue;
        };
        for (i, &(node, right)) in tree[window[1] as usize].iter().enumerate() {
            let d = gains[(cache[i].clamp(-LIMIT, LIMIT) + LIMIT) as usize][right as usize];
            let s = stats.entry(mix(h ^ u64::from(node))).or_default();
            s[0] += i64::from(d[0]);
            s[1] += i64::from(d[1]);
        }
    }
    let floor = (cost * 1024.0).round() as i64;
    let keys = |dir: usize| {
        stats
            .iter()
            .filter(|(_, s)| s[dir] > floor)
            .map(|(&k, _)| k)
            .collect()
    };
    layer.pos = Bank::fit(keys(0), bits);
    layer.neg = Bank::fit(keys(1), bits);
    for (p, (window, cache)) in train.windows(2).zip(logits.iter_mut()).enumerate() {
        let Some(h) = layer.context(&train[p - p % T..=p]) else {
            continue;
        };
        for (i, &(node, _)) in tree[window[1] as usize].iter().enumerate() {
            cache[i] += layer.vote(mix(h ^ u64::from(node)));
        }
    }
    layer
}

pub fn run() {
    let args: HashMap<String, String> = env::args()
        .skip(1)
        .map(|a| {
            let (k, v) = a.split_once('=').expect("use key=value");
            (k.to_owned(), v.to_owned())
        })
        .collect();
    let get = |k: &str, d: &str| args.get(k).cloned().unwrap_or_else(|| d.to_owned());
    let dev = get("dev", "1") == "1";
    let data = fs::read("input.txt").unwrap();
    let (train, test) = data.split_at(data.len() * 9 / 10);
    let (train, hold) = if dev {
        train.split_at(train.len() * 95 / 100)
    } else {
        (train, test)
    };
    let starts = if dev {
        (0..hold.len() - T).step_by(T).collect::<Vec<_>>()
    } else {
        fs::read_to_string("eval/float-b128-windows.txt")
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect()
    };
    if let Some(name) = args.get("load") {
        let m = Model::load(name);
        if let Some(path) = args.get("windowloss") {
            let all = (0..hold.len() - T).step_by(T).collect::<Vec<_>>();
            let mut f = std::io::BufWriter::new(fs::File::create(path).unwrap());
            for windows in [&starts, &all] {
                for &s in windows {
                    writeln!(f, "{s} {:.9}", m.score(hold, &[s])).unwrap();
                }
            }
        }
        if let Some(prompt) = args.get("prompt") {
            let mut context = prompt.as_bytes().to_vec();
            assert!(!context.is_empty());
            let mut random = 1u64;
            let mut sampler = sample::Sampler::new(&m);
            for _ in 0..get("generate", "200").parse().unwrap() {
                random = mix(random.wrapping_add(0x9e3779b97f4a7c15));
                let u = (random >> 11) as f64 / (1u64 << 53) as f64;
                let c = sampler.draw(&context[context.len().saturating_sub(T)..], u);
                context.push(c);
            }
            println!("{}", String::from_utf8_lossy(&context));
            return;
        }
        if let Some(reps) = args.get("bench") {
            let n: usize = reps.parse().unwrap();
            assert!(n > 0);
            let mut out = vec![0.0; m.vocab.len()];
            let clock = Instant::now();
            for i in 0..n {
                let s = starts[i % starts.len()];
                for t in 1..=T {
                    m.distribution(&hold[s..s + t], &mut out);
                    std::hint::black_box(&out);
                }
            }
            println!(
                "us/token {:.4}",
                clock.elapsed().as_secs_f64() * 1e6 / (n * T) as f64
            );
        }
        println!("loss {:.7}", m.score(hold, &starts));
        return;
    }
    let clock = Instant::now();
    let mut vocab = train.to_vec();
    vocab.sort_unstable();
    vocab.dedup();
    assert!(vocab.len() > 1 && vocab.len() < 256);
    let mut m = Model {
        plan: vec![],
        flat: get("flat", "0") == "1",
        tree: paths(&vocab),
        vocab,
        layers: Vec::new(),
    };
    if let Some(reg) = args.get("tree") {
        m.tree = tree::learned(train, &m.vocab, reg.parse().unwrap());
    }
    let cost: f64 = get("cost", "4").parse().unwrap();
    let bits: usize = get("bits", "12").parse().unwrap();
    let rounds: usize = get("rounds", "2").parse().unwrap();
    let max_order: u8 = get("order", "7").parse().unwrap();
    let gain: u8 = get("gain", "6").parse().unwrap();
    let schedule = get("schedule", "plain");
    let families: Vec<u8> = get("families", "")
        .bytes()
        .map(|c| {
            assert!((b'1'..=b'4').contains(&c));
            c - b'0'
        })
        .collect();
    assert!(
        max_order < 16 && rounds > 0 && gain > 0 && gain <= 32 && cost >= 0.0 && cost.is_finite()
    );
    assert!(rounds * (1 + max_order as usize + 4 * families.len()) < 256);
    if m.flat {
        flat::train(
            &mut m,
            train,
            max_order,
            rounds,
            gain,
            cost,
            bits,
            get("kn", "0").parse().unwrap(),
            get("fold", "0") == "1",
        );
    } else {
        let mut logits = vec![Logits::default(); train.len() - 1];
        for round in 0..rounds {
            let orders: Vec<u8> = (0..=max_order)
                .chain(
                    families
                        .iter()
                        .flat_map(|f| (1..=4).map(move |o| 16 * f + o)),
                )
                .collect();
            for order in orders {
                let gain = if schedule == "coarse" && round == 0 && order < 3 {
                    gain * (4 - order)
                } else {
                    gain
                };
                let layer = Layer {
                    order,
                    fold: round % 2 == 0,
                    gain: if round > 1 { gain.div_ceil(2) } else { gain },
                    pos: Bank::default(),
                    neg: Bank::default(),
                };
                let layer = fit_layer(train, &m.tree, &mut logits, layer, cost, bits);
                m.layers.push(layer);
            }
        }
    }
    m.save(&get("out", "suffix.weights"));
    let secs = clock.elapsed().as_secs_f64();
    println!(
        "bytes {} seconds {:.4} layers {} training_chars {} loss {:.7}",
        fs::metadata(get("out", "suffix.weights")).unwrap().len(),
        secs,
        m.layers.len(),
        train.len(),
        m.score(hold, &starts)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity_constraints_hold_for_all_inserted_contexts() {
        let keys: Vec<_> = (0..10000).map(mix).collect();
        for bits in [0, 12] {
            let bank = Bank::fit(keys.clone(), bits);
            assert!(keys.iter().all(|&k| bank.fires(k)));
            assert!((10000..20000).map(mix).filter(|&k| bank.fires(k)).count() < 200);
        }
    }
    #[test]
    fn learned_tree_assigns_a_normalized_distribution_after_reload() {
        let text = b"ab ca\nab cab\nab ca\nab cab\nab ca\nab cab\nab ca\nab cab\n";
        let vocab = b"\n abc".to_vec();
        let tree = tree::learned(text, &vocab, 0.03);
        let mut logits = vec![Logits::default(); text.len() - 1];
        let l = fit_layer(
            text,
            &tree,
            &mut logits,
            Layer {
                order: 1,
                fold: true,
                gain: 4,
                pos: Bank::default(),
                neg: Bank::default(),
            },
            0.0,
            0,
        );
        let model = Model {
            plan: vec![],
            tree,
            vocab,
            flat: false,
            layers: vec![l],
        };
        let path = std::env::temp_dir().join(format!("test-gates-{}", std::process::id()));
        model.save(path.to_str().unwrap());
        let m = Model::load(path.to_str().unwrap());
        fs::remove_file(path).unwrap();
        let mut total = 0.0;
        for j in 1..=T {
            let mut p = vec![0.; m.vocab.len()];
            m.distribution(&text[..j], &mut p);
            assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
            let mut indices = (0..p.len()).collect::<Vec<_>>();
            indices.sort_by_key(|&i| {
                m.tree[m.vocab[i] as usize]
                    .iter()
                    .map(|x| x.1)
                    .collect::<Vec<_>>()
            });
            let mut lower = 0.;
            let mut sampler = sample::Sampler::new(&m);
            for i in indices {
                assert_eq!(sampler.draw(&text[..j], lower + p[i] * 0.5), m.vocab[i]);
                lower += p[i];
            }
            total -= p[m.vocab.binary_search(&text[j]).unwrap()].ln();
        }
        assert!((m.score(text, &[0]) - total / T as f64).abs() < 1e-12);
    }
}
