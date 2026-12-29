#[cfg(target_arch = "wasm32")]
mod wgsl_runner;

use fusor::{Device, Tensor};
use serde::Serialize;

pub(crate) const MAGIC: &[u8; 4] = b"B7M1";

#[derive(Clone, Debug, Serialize)]
pub struct ModelConfig {
    pub vocab: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp_dim: usize,
    pub max_t: usize,
    pub groups: usize,
    pub packed_bytes: usize,
}

pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("unexpected EOF at {} (need {} bytes)", self.pos, n));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_f32_vec(&mut self, expected_len: usize) -> Result<Vec<f32>, String> {
        let nbytes = self.read_u32()? as usize;
        if nbytes != expected_len * 4 {
            return Err(format!(
                "f32 tensor size mismatch: got {} bytes, expected {}",
                nbytes,
                expected_len * 4
            ));
        }
        let raw = self.read_bytes(nbytes)?;
        let mut out = Vec::with_capacity(expected_len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Read raw 2-bit packed bytes + scale without unpacking to f32 (for direct WGSL u32 kernels).
    #[allow(dead_code)]
    pub(crate) fn read_w2_raw(&mut self) -> Result<(f32, &'a [u8]), String> {
        let sw = self.read_f32()?;
        let nbytes = self.read_u32()? as usize;
        let packed = self.read_bytes(nbytes)?;
        Ok((sw, packed))
    }

    /// Unpack 2-bit-plane W2 weights: code in {0,1,2,3} -> {-3,-1,+1,+3} * sw.
    fn read_w2_unpacked(&mut self, numel: usize) -> Result<(f32, Vec<f32>), String> {
        let sw = self.read_f32()?;
        let nbytes = self.read_u32()? as usize;
        let packed = self.read_bytes(nbytes)?;
        let mut out = Vec::with_capacity(numel);
        const LUT: [f32; 4] = [-3.0, -1.0, 1.0, 3.0];
        for &byte in packed {
            if out.len() < numel {
                out.push(LUT[(byte & 3) as usize] * sw);
            }
            if out.len() < numel {
                out.push(LUT[((byte >> 2) & 3) as usize] * sw);
            }
            if out.len() < numel {
                out.push(LUT[((byte >> 4) & 3) as usize] * sw);
            }
            if out.len() < numel {
                out.push(LUT[((byte >> 6) & 3) as usize] * sw);
            }
        }
        if out.len() != numel {
            return Err(format!(
                "w2 tensor numel mismatch: got {}, expected {}",
                out.len(),
                numel
            ));
        }
        Ok((sw, out))
    }
}

/// Exact 4-bit RMS-scaled activation quantization matching `quant_a_4plane_rms` in binlm_v6.py:
///   rms  = sqrt(mean(x^2, dim=-1, keepdim=True) + 1e-6)
///   exp  = round(log2(max(rms * 0.2, 1e-6)))
///   step = exp2(exp)
///   idx  = clamp(floor((x / step + 16.0) * 0.5), 0.0, 15.0)
///   q    = 2.0 * idx - 15.0
fn quant_a_4plane_rms(x: &Tensor<2, f32>) -> (Tensor<2, f32>, Tensor<2, f32>) {
    let rms = x.sqr().mean_keepdim(1).add_scalar(1e-6_f32).sqrt();
    let exp = rms
        .mul_scalar(0.2_f32)
        .max_scalar(1e-6_f32)
        .log2()
        .round();
    let step = exp.exp2();
    let xn = x.div_(&step);
    let idx = xn
        .add_scalar(16.0_f32)
        .mul_scalar(0.5_f32)
        .floor()
        .max_scalar(0.0_f32)
        .min_scalar(15.0_f32);
    let q = idx.mul_scalar(2.0_f32).sub_scalar(15.0_f32);
    (q, step)
}

struct MonarchW2A4Linear {
    in_f: usize,
    out_f: usize,
    g: usize,
    in_b: usize,
    mid_b: usize,
    _out_b: usize,
    /// Pre-scaled 2-bit weights: `[g, mid_b, in_b]` with values in `{-3,-1,+1,+3} * sw1`.
    w1: Tensor<3, f32>,
    /// Pre-scaled 2-bit weights: `[mid_b, out_b, g]` with values in `{-3,-1,+1,+3} * sw2`.
    w2: Tensor<3, f32>,
}

impl MonarchW2A4Linear {
    fn load(
        cur: &mut Cursor<'_>,
        device: &Device,
        in_f: usize,
        out_f: usize,
        g: usize,
    ) -> Result<Self, String> {
        let in_b = in_f / g;
        let mid_b = in_f.min(out_f) / g;
        let out_b = out_f / mid_b;
        let (_sw1, w1_data) = cur.read_w2_unpacked(g * mid_b * in_b)?;
        let (_sw2, w2_data) = cur.read_w2_unpacked(mid_b * out_b * g)?;
        let w1 = Tensor::from_slice(device, [g, mid_b, in_b], &w1_data);
        let w2 = Tensor::from_slice(device, [mid_b, out_b, g], &w2_data);
        Ok(Self {
            in_f,
            out_f,
            g,
            in_b,
            mid_b,
            _out_b: out_b,
            w1,
            w2,
        })
    }

    fn forward(&self, x: &Tensor<2, f32>) -> Tensor<2, f32> {
        let t = x.dim(0);
        // Factor 1: [g, T, in_b] @ [g, mid_b, in_b]^T -> [g, T, mid_b]
        let (xq1, step1) = quant_a_4plane_rms(x);
        let x1 = xq1.reshape::<3>([t, self.g, self.in_b]).transpose(0, 1);
        let y1 = x1.matmul_t(&self.w1);
        let step1_3d = step1.reshape::<3>([t, 1, 1]);
        let y1: Tensor<3, f32> = y1.transpose(0, 1).mul_(&step1_3d); // [T, g, mid_b]

        // Static Monarch permutation P: [T, g, mid_b] -> [T, mid_b, g]
        let y1_p = y1.transpose(1, 2).reshape::<2>([t, self.mid_b * self.g]);

        // Factor 2: [mid_b, T, g] @ [mid_b, out_b, g]^T -> [mid_b, T, out_b]
        let (xq2, step2) = quant_a_4plane_rms(&y1_p);
        let x2 = xq2.reshape::<3>([t, self.mid_b, self.g]).transpose(0, 1);
        let y2 = x2.matmul_t(&self.w2);
        let step2_3d = step2.reshape::<3>([t, 1, 1]);
        let y2: Tensor<3, f32> = y2.transpose(0, 1).mul_(&step2_3d); // [T, mid_b, out_b]
        y2.reshape::<2>([t, self.out_f])
    }
}

struct MonarchBlock {
    heads: usize,
    dh: usize,
    n1: Tensor<1, f32>,
    qkv: MonarchW2A4Linear,
    pos_bias: Vec<f32>, // [heads * max_t]
    o: MonarchW2A4Linear,
    n2: Tensor<1, f32>,
    up12: MonarchW2A4Linear,
    down: MonarchW2A4Linear,
}

impl MonarchBlock {
    fn load(cur: &mut Cursor<'_>, device: &Device, cfg: &ModelConfig) -> Result<Self, String> {
        let d = cfg.d;
        let n1 = Tensor::from_slice(device, [d], &cur.read_f32_vec(d)?);
        let qkv = MonarchW2A4Linear::load(cur, device, d, 3 * d, cfg.groups)?;
        let pos_bias = cur.read_f32_vec(cfg.heads * cfg.max_t)?;
        let o = MonarchW2A4Linear::load(cur, device, d, d, cfg.groups)?;
        let n2 = Tensor::from_slice(device, [d], &cur.read_f32_vec(d)?);
        let up12 = MonarchW2A4Linear::load(cur, device, d, 2 * cfg.mlp_dim, cfg.groups)?;
        let down = MonarchW2A4Linear::load(cur, device, cfg.mlp_dim, d, cfg.groups)?;
        Ok(Self {
            heads: cfg.heads,
            dh: d / cfg.heads,
            n1,
            qkv,
            pos_bias,
            o,
            n2,
            up12,
            down,
        })
    }

    fn forward(&self, x: &Tensor<2, f32>, device: &Device, max_t: usize) -> Tensor<2, f32> {
        let t = x.dim(0);
        let d = self.heads * self.dh;

        // Pre-norm + QKV Monarch projection
        let nx = x.rms_norm(&self.n1, 1e-5);
        let qkv = self.qkv.forward(&nx); // [T, 3*D]
        let q = qkv
            .narrow(1, 0, d)
            .reshape::<3>([t, self.heads, self.dh])
            .transpose(0, 1); // [H, T, DH]
        let k = qkv
            .narrow(1, d, d)
            .reshape::<3>([t, self.heads, self.dh])
            .transpose(0, 1);
        let v = qkv
            .narrow(1, 2 * d, d)
            .reshape::<3>([t, self.heads, self.dh])
            .transpose(0, 1);

        // Causal relative position-bias mask [H, T, T]
        let mut bias_data = vec![f32::NEG_INFINITY; self.heads * t * t];
        for h in 0..self.heads {
            let pb_h = &self.pos_bias[h * max_t..(h + 1) * max_t];
            for i in 0..t {
                for j in 0..=i {
                    bias_data[(h * t + i) * t + j] = pb_h[i - j];
                }
            }
        }
        let bias = Tensor::from_slice(device, [self.heads, t, t], &bias_data);
        let scale = 1.0_f32 / (self.dh as f32).sqrt();
        let scores = q.matmul_t(&k).mul_scalar(scale).add(&bias);
        let attn = scores.softmax_last_dim();
        let ctx = attn
            .matmul(&v) // [H, T, DH]
            .transpose(0, 1) // [T, H, DH]
            .reshape::<2>([t, d]);
        let x = x.add(&self.o.forward(&ctx));

        // Pre-norm + SwiGLU MLP
        let nx2 = x.rms_norm(&self.n2, 1e-5);
        let u = self.up12.forward(&nx2);
        let m = self.down.in_f;
        let u1 = u.narrow(1, 0, m);
        let u2 = u.narrow(1, m, m);
        let h_mlp = u1.silu().mul(&u2);
        x.add(&self.down.forward(&h_mlp))
    }
}

pub struct BinLMV7Monarch {
    pub cfg: ModelConfig,
    device: Device,
    emb: Tensor<2, f32>,    // [vocab, d]
    blocks: Vec<MonarchBlock>,
    norm_f: Tensor<1, f32>, // [d]
    head_w: Tensor<2, f32>, // [vocab, d]
    head_b: Tensor<2, f32>, // [1, vocab]
}

impl BinLMV7Monarch {
    pub fn from_b7m_bytes(bytes: &[u8], device: Device) -> Result<Self, String> {
        let mut cur = Cursor::new(bytes);
        if cur.read_bytes(4)? != MAGIC {
            return Err("invalid .b7m magic (expected B7M1)".into());
        }
        let cfg = ModelConfig {
            vocab: cur.read_u32()? as usize,
            d: cur.read_u32()? as usize,
            layers: cur.read_u32()? as usize,
            heads: cur.read_u32()? as usize,
            mlp_dim: cur.read_u32()? as usize,
            max_t: cur.read_u32()? as usize,
            groups: cur.read_u32()? as usize,
            packed_bytes: bytes.len(),
        };

        let (_se, emb_data) = cur.read_w2_unpacked(cfg.vocab * cfg.d)?;
        let emb = Tensor::from_slice(&device, [cfg.vocab, cfg.d], &emb_data);

        let mut blocks = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            blocks.push(MonarchBlock::load(&mut cur, &device, &cfg)?);
        }

        let norm_f = Tensor::from_slice(&device, [cfg.d], &cur.read_f32_vec(cfg.d)?);
        let (_sh, head_w_data) = cur.read_w2_unpacked(cfg.vocab * cfg.d)?;
        let head_w = Tensor::from_slice(&device, [cfg.vocab, cfg.d], &head_w_data);
        let head_b = Tensor::from_slice(&device, [1, cfg.vocab], &cur.read_f32_vec(cfg.vocab)?);

        Ok(Self {
            cfg,
            device,
            emb,
            blocks,
            norm_f,
            head_w,
            head_b,
        })
    }

    /// Forward pass returning `[T, vocab]` logits as a `fusor::Tensor<2, f32>`.
    pub fn forward(&self, ids: &[u32]) -> Tensor<2, f32> {
        let t = ids.len();
        let idx = Tensor::from_slice(&self.device, [t], ids);
        let mut x = self.emb.index_select(0, &idx); // [T, D]
        for blk in &self.blocks {
            x = blk.forward(&x, &self.device, self.cfg.max_t);
        }
        let x_norm = x.rms_norm(&self.norm_f, 1e-5);
        let (xq, step) = quant_a_4plane_rms(&x_norm);
        let scaled: Tensor<2, f32> = xq.matmul_t(&self.head_w).mul_(&step);
        scaled.add_(&self.head_b)
    }

    /// Async forward returning only the last token's logits `[vocab]`.
    pub async fn forward_last_logits(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let t = ids.len();
        let logits = self.forward(ids);
        let last = logits.narrow(0, t - 1, 1);
        let slice = last
            .as_slice()
            .await
            .map_err(|e| format!("fusor readback error: {e:?}"))?;
        slice
            .slice()
            .to_vec_f32()
            .map_err(|e| format!("fusor to_vec_f32 error: {e:?}"))
    }
}

/// Sample next token ID from logits (temperature <= 0 -> greedy argmax).
pub fn sample_token(logits: &[f32], temperature: f32, top_k: usize, rng_u32: u32) -> u32 {
    if temperature <= 0.0 || top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / temperature))
        .collect();
    let k = top_k.min(pairs.len()).max(1);
    pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    let max_v = pairs
        .iter()
        .map(|p| p.1)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = pairs
        .into_iter()
        .map(|(i, v)| (i, (v - max_v).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    let mut r = (rng_u32 as f32 / (u32::MAX as f32)) * sum;
    for (i, p) in probs.drain(..) {
        r -= p;
        if r <= 0.0 {
            return i as u32;
        }
    }
    0
}

// ======================= WASM / WebGPU Bindings =======================

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use crate::wgsl_runner::WgslMonarchEngine;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct MonarchRunner {
        engine: WgslMonarchEngine,
        rng_state: u32,
    }

    #[wasm_bindgen]
    impl MonarchRunner {
        /// Load a 2-bit packed `.b7m` model directly into packed u32 WebGPU buffers (hand-written WGSL + KV-cache).
        #[wasm_bindgen]
        pub async fn load(b7m_bytes: &[u8]) -> Result<MonarchRunner, JsValue> {
            console_error_panic_hook::set_once();
            let engine = WgslMonarchEngine::from_b7m_bytes(b7m_bytes)
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            Ok(MonarchRunner {
                engine,
                rng_state: 0x9E37_79B9,
            })
        }

        #[wasm_bindgen]
        pub fn config_json(&self) -> String {
            serde_json::to_string(&self.engine.cfg).unwrap_or_default()
        }

        fn next_rng(&mut self) -> u32 {
            let mut s = self.rng_state;
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            self.rng_state = s;
            s
        }

        /// Prefill prompt into KV-cache and sample the first generated token.
        #[wasm_bindgen]
        pub async fn prefill_and_sample(
            &mut self,
            ids: &[u32],
            temperature: f32,
            top_k: usize,
        ) -> Result<u32, JsValue> {
            let max_t = self.engine.cfg.max_t;
            let ctx = if ids.len() > max_t {
                &ids[ids.len() - max_t..]
            } else {
                ids
            };
            let logits = self
                .engine
                .prefill(ctx)
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            let r = self.next_rng();
            Ok(sample_token(&logits, temperature, top_k, r))
        }

        /// O(1) KV-cached autoregressive decode of one token using hand-written 2-bit WGSL kernels.
        #[wasm_bindgen]
        pub async fn decode_and_sample(
            &mut self,
            token_id: u32,
            temperature: f32,
            top_k: usize,
        ) -> Result<u32, JsValue> {
            let logits = self
                .engine
                .decode_one(token_id)
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            let r = self.next_rng();
            Ok(sample_token(&logits, temperature, top_k, r))
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn parity_against_pytorch_b7m() {
        let b7m_path = "/tmp/test_monarch.b7m";
        let ref_path = "/tmp/test_monarch_ref.json";
        if !std::path::Path::new(b7m_path).exists() {
            return;
        }
        let bytes = std::fs::read(b7m_path).unwrap();
        let ref_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(ref_path).unwrap()).unwrap();
        let ids: Vec<u32> = ref_json["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let expected: Vec<f32> = ref_json["last_logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();

        let device = Device::cpu();
        let model = BinLMV7Monarch::from_b7m_bytes(&bytes, device).unwrap();
        let logits = model.forward(&ids);
        let last = logits.narrow(0, ids.len() - 1, 1).to_flat();
        let max_diff = last
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("fusor BinLM-v7-Monarch vs PyTorch max_diff = {max_diff:.6e}");
        assert!(max_diff < 1e-4, "max_diff too large: {max_diff}");
    }
}
