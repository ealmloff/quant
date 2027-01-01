#![cfg(target_arch = "wasm32")]

use bytemuck::{Pod, Zeroable};
use futures_channel::oneshot;

use crate::{Cursor, MAGIC, ModelConfig};

const WGSL_EMBED: &str = r#"
struct EmbedParams { token_id: u32, d: u32, sw: f32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: EmbedParams;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.d) { return; }
    let idx = p.token_id * p.d + i;
    let word = w[idx >> 4u];
    let code = (word >> ((idx & 15u) << 1u)) & 3u;
    out[i] = f32(i32(code) * 2 - 3) * p.sw;
}
"#;

const WGSL_NORM_QUANT: &str = r#"
struct NormQuantParams { n: u32, do_norm: u32, eps: f32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: NormQuantParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> xq: array<i32>;
@group(0) @binding(4) var<storage, read_write> step_out: array<f32>;

var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n = p.n;
    var s: f32 = 0.0;
    for (var i = tid; i < n; i += 256u) {
        let v = x[i];
        s += v * v;
    }
    sh[tid] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { sh[tid] += sh[tid + stride]; }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(sh[0] / f32(n) + p.eps);
    workgroupBarrier();

    var a_rms: f32;
    if (p.do_norm != 0u) {
        var s2: f32 = 0.0;
        for (var i = tid; i < n; i += 256u) {
            let v = x[i] * inv_rms * w[i];
            s2 += v * v;
        }
        sh[tid] = s2;
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) { sh[tid] += sh[tid + stride]; }
            workgroupBarrier();
        }
        a_rms = sqrt(sh[0] / f32(n) + 1e-6);
    } else {
        a_rms = sqrt(sh[0] / f32(n) + 1e-6);
    }

    let step = exp2(round(log2(max(a_rms * 0.2, 1e-6))));
    let inv_step = 1.0 / step;
    if (tid == 0u) { step_out[0] = step; }

    for (var i = tid; i < n; i += 256u) {
        var v = x[i];
        if (p.do_norm != 0u) { v = v * inv_rms * w[i]; }
        let idx = clamp(floor((v * inv_step + 16.0) * 0.5), 0.0, 15.0);
        xq[i] = i32(idx) * 2 - 15;
    }
}
"#;

const WGSL_B1: &str = r#"
struct B1Params { g: u32, mid_b: u32, in_b: u32, sw: f32 };
@group(0) @binding(0) var<uniform> p: B1Params;
@group(0) @binding(1) var<storage, read> xq: array<i32>;
@group(0) @binding(2) var<storage, read> step_in: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> sh: array<i32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let m = wid.x;
    let g = wid.y;
    let tid = lid.x;
    let words_per_row = p.in_b >> 4u;
    let w_row_base = (g * p.mid_b + m) * words_per_row;
    let x_base = g * p.in_b;

    var acc: i32 = 0;
    for (var w_i = tid; w_i < words_per_row; w_i += 64u) {
        let word = w1[w_row_base + w_i];
        let xb = x_base + (w_i << 4u);
        acc += (i32((word >>  0u) & 3u) * 2 - 3) * xq[xb +  0u];
        acc += (i32((word >>  2u) & 3u) * 2 - 3) * xq[xb +  1u];
        acc += (i32((word >>  4u) & 3u) * 2 - 3) * xq[xb +  2u];
        acc += (i32((word >>  6u) & 3u) * 2 - 3) * xq[xb +  3u];
        acc += (i32((word >>  8u) & 3u) * 2 - 3) * xq[xb +  4u];
        acc += (i32((word >> 10u) & 3u) * 2 - 3) * xq[xb +  5u];
        acc += (i32((word >> 12u) & 3u) * 2 - 3) * xq[xb +  6u];
        acc += (i32((word >> 14u) & 3u) * 2 - 3) * xq[xb +  7u];
        acc += (i32((word >> 16u) & 3u) * 2 - 3) * xq[xb +  8u];
        acc += (i32((word >> 18u) & 3u) * 2 - 3) * xq[xb +  9u];
        acc += (i32((word >> 20u) & 3u) * 2 - 3) * xq[xb + 10u];
        acc += (i32((word >> 22u) & 3u) * 2 - 3) * xq[xb + 11u];
        acc += (i32((word >> 24u) & 3u) * 2 - 3) * xq[xb + 12u];
        acc += (i32((word >> 26u) & 3u) * 2 - 3) * xq[xb + 13u];
        acc += (i32((word >> 28u) & 3u) * 2 - 3) * xq[xb + 14u];
        acc += (i32((word >> 30u) & 3u) * 2 - 3) * xq[xb + 15u];
    }
    sh[tid] = acc;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { sh[tid] += sh[tid + stride]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out[m * p.g + g] = f32(sh[0]) * step_in[0] * p.sw;
    }
}
"#;

const WGSL_B2: &str = r#"
struct B2Params { g: u32, mid_b: u32, out_b: u32, mode: u32, sw: f32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> p: B2Params;
@group(0) @binding(1) var<storage, read> xq: array<i32>;
@group(0) @binding(2) var<storage, read> step_in: array<f32>;
@group(0) @binding(3) var<storage, read> w2: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

fn b2_dot_at(flat_out: u32) -> f32 {
    let m = flat_out / p.out_b;
    let x_base = m * p.g;
    let w_base = flat_out * p.g;
    var acc: i32 = 0;
    for (var k = 0u; k < p.g; k++) {
        let idx = w_base + k;
        let word = w2[idx >> 4u];
        let code = (word >> ((idx & 15u) << 1u)) & 3u;
        acc += (i32(code) * 2 - 3) * xq[x_base + k];
    }
    return f32(acc) * step_in[0] * p.sw;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = p.mid_b * p.out_b;
    if (p.mode == 2u) {
        let half_n = total >> 1u;
        if (idx >= half_n) { return; }
        let u1 = b2_dot_at(idx);
        let u2 = b2_dot_at(idx + half_n);
        out[idx] = (u1 / (1.0 + exp(-u1))) * u2;
    } else {
        if (idx >= total) { return; }
        let v = b2_dot_at(idx);
        if (p.mode == 1u) {
            out[idx] = out[idx] + v;
        } else {
            out[idx] = v;
        }
    }
}
"#;

const WGSL_ATTN: &str = r#"
struct AttnParams { heads: u32, dh: u32, pos: u32, max_t: u32, scale: f32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> p: AttnParams;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> pos_bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> ctx: array<f32>;

var<workgroup> sh_scores: array<f32, 1024>;
var<workgroup> sh_red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wid.x;
    let tid = lid.x;
    let dh = p.dh;
    let d = p.heads * dh;
    let pos = p.pos;
    let max_t = p.max_t;
    let kv_head_base = h * max_t * dh;

    for (var i = tid; i < dh; i += 64u) {
        let qkv_off = h * dh + i;
        k_cache[kv_head_base + pos * dh + i] = qkv[d + qkv_off];
        v_cache[kv_head_base + pos * dh + i] = qkv[2u * d + qkv_off];
    }
    workgroupBarrier();

    let pb_base = h * max_t;
    let q_base = h * dh;
    for (var j = tid; j <= pos; j += 64u) {
        var dot: f32 = 0.0;
        let k_base = kv_head_base + j * dh;
        for (var i = 0u; i < dh; i++) {
            dot += qkv[q_base + i] * k_cache[k_base + i];
        }
        sh_scores[j] = dot * p.scale + pos_bias[pb_base + (pos - j)];
    }
    workgroupBarrier();

    var mx: f32 = -1e30;
    for (var j = tid; j <= pos; j += 64u) { mx = max(mx, sh_scores[j]); }
    sh_red[tid] = mx;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { sh_red[tid] = max(sh_red[tid], sh_red[tid + stride]); }
        workgroupBarrier();
    }
    let global_max = sh_red[0];
    workgroupBarrier();

    var ex_sum: f32 = 0.0;
    for (var j = tid; j <= pos; j += 64u) {
        let e = exp(sh_scores[j] - global_max);
        sh_scores[j] = e;
        ex_sum += e;
    }
    sh_red[tid] = ex_sum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { sh_red[tid] += sh_red[tid + stride]; }
        workgroupBarrier();
    }
    let inv_sum = 1.0 / sh_red[0];
    workgroupBarrier();

    for (var i = tid; i < dh; i += 64u) {
        var out_v: f32 = 0.0;
        for (var j = 0u; j <= pos; j++) {
            out_v += (sh_scores[j] * inv_sum) * v_cache[kv_head_base + j * dh + i];
        }
        ctx[h * dh + i] = out_v;
    }
}
"#;

const WGSL_HEAD: &str = r#"
struct HeadParams { vocab: u32, d: u32, sw: f32, _pad: u32 };
@group(0) @binding(0) var<uniform> p: HeadParams;
@group(0) @binding(1) var<storage, read> xq: array<i32>;
@group(0) @binding(2) var<storage, read> step_in: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<u32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> logits: array<f32>;

var<workgroup> sh: array<i32, 64>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let v = wid.x;
    let tid = lid.x;
    let words_per_row = p.d >> 4u;
    let w_row_base = v * words_per_row;

    var acc: i32 = 0;
    for (var w_i = tid; w_i < words_per_row; w_i += 64u) {
        let word = w[w_row_base + w_i];
        let xb = w_i << 4u;
        acc += (i32((word >>  0u) & 3u) * 2 - 3) * xq[xb +  0u];
        acc += (i32((word >>  2u) & 3u) * 2 - 3) * xq[xb +  1u];
        acc += (i32((word >>  4u) & 3u) * 2 - 3) * xq[xb +  2u];
        acc += (i32((word >>  6u) & 3u) * 2 - 3) * xq[xb +  3u];
        acc += (i32((word >>  8u) & 3u) * 2 - 3) * xq[xb +  4u];
        acc += (i32((word >> 10u) & 3u) * 2 - 3) * xq[xb +  5u];
        acc += (i32((word >> 12u) & 3u) * 2 - 3) * xq[xb +  6u];
        acc += (i32((word >> 14u) & 3u) * 2 - 3) * xq[xb +  7u];
        acc += (i32((word >> 16u) & 3u) * 2 - 3) * xq[xb +  8u];
        acc += (i32((word >> 18u) & 3u) * 2 - 3) * xq[xb +  9u];
        acc += (i32((word >> 20u) & 3u) * 2 - 3) * xq[xb + 10u];
        acc += (i32((word >> 22u) & 3u) * 2 - 3) * xq[xb + 11u];
        acc += (i32((word >> 24u) & 3u) * 2 - 3) * xq[xb + 12u];
        acc += (i32((word >> 26u) & 3u) * 2 - 3) * xq[xb + 13u];
        acc += (i32((word >> 28u) & 3u) * 2 - 3) * xq[xb + 14u];
        acc += (i32((word >> 30u) & 3u) * 2 - 3) * xq[xb + 15u];
    }
    sh[tid] = acc;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) { sh[tid] += sh[tid + stride]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        logits[v] = f32(sh[0]) * step_in[0] * p.sw + b[v];
    }
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EmbedParams {
    token_id: u32,
    d: u32,
    sw: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct NormQuantParams {
    n: u32,
    do_norm: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct B1Params {
    g: u32,
    mid_b: u32,
    in_b: u32,
    sw: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct B2Params {
    g: u32,
    mid_b: u32,
    out_b: u32,
    mode: u32,
    sw: f32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AttnParams {
    heads: u32,
    dh: u32,
    pos: u32,
    max_t: u32,
    scale: f32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct HeadParams {
    vocab: u32,
    d: u32,
    sw: f32,
    _pad: u32,
}

fn make_storage_buf(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let aligned = ((bytes.len() + 3) & !3).max(4);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: aligned as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra_usage,
        mapped_at_creation: false,
    });
    if bytes.len() == aligned {
        queue.write_buffer(&buf, 0, bytes);
    } else {
        let mut padded = vec![0u8; aligned];
        padded[..bytes.len()].copy_from_slice(bytes);
        queue.write_buffer(&buf, 0, &padded);
    }
    buf
}

fn make_empty_storage(
    device: &wgpu::Device,
    nbytes: usize,
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let aligned = ((nbytes + 3) & !3).max(4);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: aligned as u64,
        usage: wgpu::BufferUsages::STORAGE | extra_usage,
        mapped_at_creation: false,
    })
}

fn make_uniform_buf<T: Pod>(device: &wgpu::Device, queue: &wgpu::Queue, val: &T) -> wgpu::Buffer {
    let bytes = bytemuck::bytes_of(val);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buf, 0, bytes);
    buf
}

struct MonarchProjBG {
    mid_b: u32,
    g: u32,
    b2_wg: u32,
    bg_b1: wgpu::BindGroup,
    bg_q2: wgpu::BindGroup,
    bg_b2: wgpu::BindGroup,
}

struct LayerBGs {
    bg_n1: wgpu::BindGroup,
    qkv: MonarchProjBG,
    bg_attn: wgpu::BindGroup,
    bg_qo: wgpu::BindGroup,
    o: MonarchProjBG,
    bg_n2: wgpu::BindGroup,
    up12: MonarchProjBG,
    bg_qdn: wgpu::BindGroup,
    down: MonarchProjBG,
}

pub struct WgslMonarchEngine {
    pub cfg: ModelConfig,
    device: wgpu::Device,
    queue: wgpu::Queue,
    p_embed: wgpu::ComputePipeline,
    p_nq: wgpu::ComputePipeline,
    p_b1: wgpu::ComputePipeline,
    p_b2: wgpu::ComputePipeline,
    p_attn: wgpu::ComputePipeline,
    p_head: wgpu::ComputePipeline,

    emb_sw: f32,
    emb_u: wgpu::Buffer,
    attn_u: wgpu::Buffer,
    bg_embed: wgpu::BindGroup,
    layers: Vec<LayerBGs>,
    bg_nf: wgpu::BindGroup,
    bg_head: wgpu::BindGroup,

    logits_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    pub pos: usize,
}

impl WgslMonarchEngine {
    pub async fn from_b7m_bytes(bytes: &[u8]) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| format!("WebGPU adapter error: {e:?}"))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("binlm-v7-monarch"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("WebGPU device error: {e:?}"))?;

        let mk_pipe = |label: &str, src: &str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_embed = mk_pipe("embed_k", WGSL_EMBED);
        let p_nq = mk_pipe("rmsnorm_quant4_k", WGSL_NORM_QUANT);
        let p_b1 = mk_pipe("monarch_b1_w2_k", WGSL_B1);
        let p_b2 = mk_pipe("monarch_b2_w2_k", WGSL_B2);
        let p_attn = mk_pipe("kv_attn_k", WGSL_ATTN);
        let p_head = mk_pipe("head_w2_k", WGSL_HEAD);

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

        let d = cfg.d;
        let g = cfg.groups;
        let m_dim = cfg.mlp_dim;
        let dh = d / cfg.heads;

        let x_buf = make_empty_storage(&device, d * 4, wgpu::BufferUsages::empty());
        let xq_buf = make_empty_storage(&device, m_dim.max(d) * 4, wgpu::BufferUsages::empty());
        let step_buf = make_empty_storage(&device, 16, wgpu::BufferUsages::empty());
        let y1_buf = make_empty_storage(&device, m_dim.max(d) * 4, wgpu::BufferUsages::empty());
        let qkv_buf = make_empty_storage(&device, 3 * d * 4, wgpu::BufferUsages::empty());
        let ctx_buf = make_empty_storage(&device, d * 4, wgpu::BufferUsages::empty());
        let h_mlp_buf = make_empty_storage(&device, m_dim * 4, wgpu::BufferUsages::empty());
        let dummy_w = make_empty_storage(&device, 16, wgpu::BufferUsages::empty());
        let logits_buf = make_empty_storage(&device, cfg.vocab * 4, wgpu::BufferUsages::COPY_SRC);
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("logits-readback"),
            size: (cfg.vocab * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (emb_sw, emb_raw) = cur.read_w2_raw()?;
        let emb_w = make_storage_buf(&device, &queue, emb_raw, wgpu::BufferUsages::empty());
        let emb_u = make_uniform_buf(
            &device,
            &queue,
            &EmbedParams {
                token_id: 0,
                d: d as u32,
                sw: emb_sw,
                _pad: 0,
            },
        );
        let bg_embed = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p_embed.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: emb_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: emb_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
            ],
        });

        let attn_u = make_uniform_buf(
            &device,
            &queue,
            &AttnParams {
                heads: cfg.heads as u32,
                dh: dh as u32,
                pos: 0,
                max_t: cfg.max_t as u32,
                scale: 1.0 / (dh as f32).sqrt(),
                _p1: 0,
                _p2: 0,
                _p3: 0,
            },
        );

        let mk_nq_bg = |x_in: &wgpu::Buffer, w_in: &wgpu::Buffer, n: usize, do_norm: u32| {
            let u = make_uniform_buf(
                &device,
                &queue,
                &NormQuantParams {
                    n: n as u32,
                    do_norm,
                    eps: 1e-5,
                    _pad: 0,
                },
            );
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &p_nq.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: x_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: w_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: xq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: step_buf.as_entire_binding() },
                ],
            })
        };

        let load_monarch = |cur: &mut Cursor<'_>,
                            in_f: usize,
                            out_f: usize,
                            mode: u32,
                            out_buf: &wgpu::Buffer|
         -> Result<MonarchProjBG, String> {
            let in_b = in_f / g;
            let mid_b = in_f.min(out_f) / g;
            let out_b = out_f / mid_b;
            let (sw1, raw1) = cur.read_w2_raw()?;
            let (sw2, raw2) = cur.read_w2_raw()?;
            let w1_buf = make_storage_buf(&device, &queue, raw1, wgpu::BufferUsages::empty());
            let w2_buf = make_storage_buf(&device, &queue, raw2, wgpu::BufferUsages::empty());

            let u1 = make_uniform_buf(
                &device,
                &queue,
                &B1Params {
                    g: g as u32,
                    mid_b: mid_b as u32,
                    in_b: in_b as u32,
                    sw: sw1,
                },
            );
            let bg_b1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &p_b1.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: xq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: step_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: w1_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: y1_buf.as_entire_binding() },
                ],
            });

            let bg_q2 = mk_nq_bg(&y1_buf, &dummy_w, mid_b * g, 0);

            let u2 = make_uniform_buf(
                &device,
                &queue,
                &B2Params {
                    g: g as u32,
                    mid_b: mid_b as u32,
                    out_b: out_b as u32,
                    mode,
                    sw: sw2,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                },
            );
            let bg_b2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &p_b2.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: xq_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: step_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: w2_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                ],
            });

            let out_elems = if mode == 2 { out_f / 2 } else { out_f };
            Ok(MonarchProjBG {
                mid_b: mid_b as u32,
                g: g as u32,
                b2_wg: ((out_elems + 255) / 256) as u32,
                bg_b1,
                bg_q2,
                bg_b2,
            })
        };

        let mut layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            let n1_w = make_storage_buf(
                &device,
                &queue,
                bytemuck::cast_slice(&cur.read_f32_vec(d)?),
                wgpu::BufferUsages::empty(),
            );
            let bg_n1 = mk_nq_bg(&x_buf, &n1_w, d, 1);
            let qkv = load_monarch(&mut cur, d, 3 * d, 0, &qkv_buf)?;

            let pb = make_storage_buf(
                &device,
                &queue,
                bytemuck::cast_slice(&cur.read_f32_vec(cfg.heads * cfg.max_t)?),
                wgpu::BufferUsages::empty(),
            );
            let k_cache =
                make_empty_storage(&device, cfg.heads * cfg.max_t * dh * 4, wgpu::BufferUsages::empty());
            let v_cache =
                make_empty_storage(&device, cfg.heads * cfg.max_t * dh * 4, wgpu::BufferUsages::empty());
            let bg_attn = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &p_attn.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: attn_u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: qkv_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: pb.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: k_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: v_cache.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: ctx_buf.as_entire_binding() },
                ],
            });

            let bg_qo = mk_nq_bg(&ctx_buf, &dummy_w, d, 0);
            let o = load_monarch(&mut cur, d, d, 1, &x_buf)?;

            let n2_w = make_storage_buf(
                &device,
                &queue,
                bytemuck::cast_slice(&cur.read_f32_vec(d)?),
                wgpu::BufferUsages::empty(),
            );
            let bg_n2 = mk_nq_bg(&x_buf, &n2_w, d, 1);
            let up12 = load_monarch(&mut cur, d, 2 * m_dim, 2, &h_mlp_buf)?;
            let bg_qdn = mk_nq_bg(&h_mlp_buf, &dummy_w, m_dim, 0);
            let down = load_monarch(&mut cur, m_dim, d, 1, &x_buf)?;

            layers.push(LayerBGs {
                bg_n1,
                qkv,
                bg_attn,
                bg_qo,
                o,
                bg_n2,
                up12,
                bg_qdn,
                down,
            });
        }

        let nf_w = make_storage_buf(
            &device,
            &queue,
            bytemuck::cast_slice(&cur.read_f32_vec(d)?),
            wgpu::BufferUsages::empty(),
        );
        let bg_nf = mk_nq_bg(&x_buf, &nf_w, d, 1);

        let (head_sw, head_raw) = cur.read_w2_raw()?;
        let head_w = make_storage_buf(&device, &queue, head_raw, wgpu::BufferUsages::empty());
        let head_b = make_storage_buf(
            &device,
            &queue,
            bytemuck::cast_slice(&cur.read_f32_vec(cfg.vocab)?),
            wgpu::BufferUsages::empty(),
        );
        let head_u = make_uniform_buf(
            &device,
            &queue,
            &HeadParams {
                vocab: cfg.vocab as u32,
                d: d as u32,
                sw: head_sw,
                _pad: 0,
            },
        );
        let bg_head = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p_head.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: head_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: xq_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: step_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: head_w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: head_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: logits_buf.as_entire_binding() },
            ],
        });

        Ok(Self {
            cfg,
            device,
            queue,
            p_embed,
            p_nq,
            p_b1,
            p_b2,
            p_attn,
            p_head,
            emb_sw,
            emb_u,
            attn_u,
            bg_embed,
            layers,
            bg_nf,
            bg_head,
            logits_buf,
            readback_buf,
            pos: 0,
        })
    }

    pub fn reset_kv(&mut self) {
        self.pos = 0;
    }

    fn dispatch_monarch<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        proj: &'a MonarchProjBG,
    ) {
        pass.set_pipeline(&self.p_b1);
        pass.set_bind_group(0, &proj.bg_b1, &[]);
        pass.dispatch_workgroups(proj.mid_b, proj.g, 1);

        pass.set_pipeline(&self.p_nq);
        pass.set_bind_group(0, &proj.bg_q2, &[]);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_pipeline(&self.p_b2);
        pass.set_bind_group(0, &proj.bg_b2, &[]);
        pass.dispatch_workgroups(proj.b2_wg, 1, 1);
    }

    fn submit_token(&mut self, token_id: u32, compute_logits: bool) {
        let pos = self.pos.min(self.cfg.max_t - 1);
        let dh = self.cfg.d / self.cfg.heads;

        self.queue.write_buffer(
            &self.emb_u,
            0,
            bytemuck::bytes_of(&EmbedParams {
                token_id,
                d: self.cfg.d as u32,
                sw: self.emb_sw,
                _pad: 0,
            }),
        );
        self.queue.write_buffer(
            &self.attn_u,
            0,
            bytemuck::bytes_of(&AttnParams {
                heads: self.cfg.heads as u32,
                dh: dh as u32,
                pos: pos as u32,
                max_t: self.cfg.max_t as u32,
                scale: 1.0 / (dh as f32).sqrt(),
                _p1: 0,
                _p2: 0,
                _p3: 0,
            }),
        );

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.p_embed);
            pass.set_bind_group(0, &self.bg_embed, &[]);
            pass.dispatch_workgroups(((self.cfg.d + 255) / 256) as u32, 1, 1);

            for l in &self.layers {
                pass.set_pipeline(&self.p_nq);
                pass.set_bind_group(0, &l.bg_n1, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                self.dispatch_monarch(&mut pass, &l.qkv);

                pass.set_pipeline(&self.p_attn);
                pass.set_bind_group(0, &l.bg_attn, &[]);
                pass.dispatch_workgroups(self.cfg.heads as u32, 1, 1);

                pass.set_pipeline(&self.p_nq);
                pass.set_bind_group(0, &l.bg_qo, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                self.dispatch_monarch(&mut pass, &l.o);

                pass.set_pipeline(&self.p_nq);
                pass.set_bind_group(0, &l.bg_n2, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                self.dispatch_monarch(&mut pass, &l.up12);

                pass.set_pipeline(&self.p_nq);
                pass.set_bind_group(0, &l.bg_qdn, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                self.dispatch_monarch(&mut pass, &l.down);
            }

            if compute_logits {
                pass.set_pipeline(&self.p_nq);
                pass.set_bind_group(0, &self.bg_nf, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.p_head);
                pass.set_bind_group(0, &self.bg_head, &[]);
                pass.dispatch_workgroups(self.cfg.vocab as u32, 1, 1);
            }
        }

        if compute_logits {
            enc.copy_buffer_to_buffer(
                &self.logits_buf,
                0,
                &self.readback_buf,
                0,
                (self.cfg.vocab * 4) as u64,
            );
        }
        self.queue.submit(Some(enc.finish()));
        self.pos += 1;
    }

    async fn read_logits(&self) -> Result<Vec<f32>, String> {
        let slice = self.readback_buf.slice(..);
        let (tx, rx) = oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Poll);
        rx.await
            .map_err(|_| "map_async channel closed".to_string())?
            .map_err(|e| format!("map_async failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let logits: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.readback_buf.unmap();
        Ok(logits)
    }

    pub async fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.reset_kv();
        if ids.is_empty() {
            return Err("empty prompt".into());
        }
        let n = ids.len();
        for (i, &tok) in ids.iter().enumerate() {
            self.submit_token(tok, i + 1 == n);
        }
        self.read_logits().await
    }

    pub async fn decode_one(&mut self, token_id: u32) -> Result<Vec<f32>, String> {
        self.submit_token(token_id, true);
        self.read_logits().await
    }
}
