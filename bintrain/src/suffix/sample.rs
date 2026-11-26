use super::*;

/// Sample by inverse CDF in tree order. Only nodes on the sampled path
/// need votes. The remaining fractional rank is uniform within each child.
pub(super) struct Sampler<'a> {
    model: &'a Model,
    children: Vec<[usize; 2]>,
    contexts: Vec<Option<u64>>,
    probabilities: Vec<f64>,
}

impl<'a> Sampler<'a> {
    pub fn new(model: &'a Model) -> Self {
        let nodes = model.vocab.len() - 1;
        let mut children = vec![[0; 2]; nodes];
        for (i, &c) in model.vocab.iter().enumerate() {
            let mut child = nodes + i;
            for &(n, right) in model.tree[c as usize].iter().rev() {
                children[n as usize][right as usize] = child;
                child = n as usize;
            }
        }
        Self {
            model,
            children,
            contexts: vec![None; model.layers.len()],
            probabilities: vec![0.; model.vocab.len()],
        }
    }

    pub fn draw(&mut self, context: &[u8], mut u: f64) -> u8 {
        let m = self.model;
        if m.flat {
            m.distribution(context, &mut self.probabilities);
            let i = self
                .probabilities
                .iter()
                .position(|p| {
                    u -= p;
                    u < 0.
                })
                .unwrap_or(m.vocab.len() - 1);
            return m.vocab[i];
        }
        for (h, layer) in self.contexts.iter_mut().zip(&m.layers) {
            *h = layer.context(context);
        }
        let mut id = m.tree[m.vocab[0] as usize][0].0 as usize;
        while id < self.children.len() {
            let score = m
                .layers
                .iter()
                .zip(&self.contexts)
                .filter_map(|(l, h)| h.map(|h| l.vote(mix(h ^ id as u64))))
                .sum::<i16>();
            let left = 1. / (1. + (f64::from(score) / SCALE).exp());
            let right = u >= left;
            u = if right {
                (u - left) / (1. - left)
            } else {
                u / left
            };
            id = self.children[id][right as usize];
        }
        m.vocab[id - self.children.len()]
    }
}
