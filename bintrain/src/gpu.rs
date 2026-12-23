#[cfg(feature = "gpu")]
use crate::{BitT, Model, Rule, H, L, MH, T};

#[cfg(feature = "gpu")]
#[repr(C)]
struct BinGpu {
    _private: [u8; 0],
}

#[cfg(feature = "gpu")]
extern "C" {
    fn bingpu_create(
        l: i32,
        h: i32,
        mh: i32,
        t: i32,
        d: i32,
        v: i32,
        b_max: i32,
        emb_rows: i32,
        previous_keys: i32,
        att_fallback: i32,
        rank_fallback: i32,
        self_only: i32,
        wa: i32,
        att_channels: u64,
        wnd_qkv: i32,
        wnd_ao: i32,
        wnd_m1: i32,
        wnd_m2: i32,
        sh_qkv: u32,
        sh_ao: u32,
        sh_m1: u32,
        sh_m2: u32,
    ) -> *mut BinGpu;
    fn bingpu_destroy(g: *mut BinGpu);
    fn bingpu_upload_emb(g: *mut BinGpu, emb_u32: *const u32);
    fn bingpu_upload_head(g: *mut BinGpu, head_u32: *const u32, hb: *const i32);
    fn bingpu_upload_soft_targets(g: *mut BinGpu, pseudo_counts: *const i16, n_ctx: i32);
    fn bingpu_upload_layer(
        g: *mut BinGpu,
        li: i32,
        qkv_w: *const u32,
        qkv_th: *const i32,
        ao_w: *const u32,
        ao_th: *const i32,
        m1_w: *const u32,
        m1_th: *const i32,
        m2_w: *const u32,
        m2_th: *const i32,
        att: *const i32,
    );
    fn bingpu_download_layer(
        g: *mut BinGpu,
        li: i32,
        qkv_w: *mut u32,
        qkv_th: *mut i32,
        ao_w: *mut u32,
        ao_th: *mut i32,
        m1_w: *mut u32,
        m1_th: *mut i32,
        m2_w: *mut u32,
        m2_th: *mut i32,
        att: *mut i32,
    );
    fn bingpu_download_head(g: *mut BinGpu, head_u32: *mut u32, hb: *mut i32);
    fn bingpu_download_emb(g: *mut BinGpu, emb_u32: *mut u32);
    fn bingpu_snapshot_layer(g: *mut BinGpu, li: i32);
    fn bingpu_restore_layer(g: *mut BinGpu, li: i32);
    fn bingpu_eval_batch(
        g: *mut BinGpu,
        b: i32,
        emb_ids: *const u32,
        tgts: *const u16,
        scale: f64,
    ) -> f64;
    fn bingpu_train_step(
        g: *mut BinGpu,
        b: i32,
        emb_ids: *const u32,
        tgts: *const u16,
        soft_rows: *const u32,
        soft_mass: i32,
        scale: f64,
        dec: u32,
        r0_sched: f64,
        rb_sched: f64,
        head_rate_sched: f64,
        qkv_budget: i32,
        freeze_emb: i32,
        freeze_head: i32,
        freeze_body: i32,
        active_layer: i32,
        use_rownorm: i32,
        do_update: i32,
        out_flips: *mut u64,
    ) -> f64;
}

#[cfg(feature = "gpu")]
fn sync_signs(b: &mut BitT) {
    for (i, s) in b.s.iter_mut().enumerate() {
        *s = if (b.w[i >> 6] >> (i & 63)) & 1 == 1 { 1 } else { -1 };
    }
}

#[cfg(feature = "gpu")]
pub struct Trainer {
    ptr: *mut BinGpu,
    b_max: usize,
    emb_ids: Vec<u32>,
    tgts: Vec<u16>,
    soft_rows: Vec<u32>,
}

#[cfg(feature = "gpu")]
impl Drop for Trainer {
    fn drop(&mut self) {
        unsafe { bingpu_destroy(self.ptr) };
    }
}

#[cfg(feature = "gpu")]
impl Trainer {
    pub fn new(m: &Model, b_max: usize) -> Self {
        assert!(matches!(m.rule, Rule::Gate), "gpu trainer currently supports rule=gate");
        assert!(m.d >= 128 && m.d % 128 == 0, "gpu trainer requires d % 128 == 0");
        assert!(m.fin.is_none() && m.tree.is_none() && m.noise.is_none() && m.skip.is_none(),
            "gpu trainer requires standard categorical head without fin/tree/noise/skip");
        let l0 = &m.layers[0];
        let ptr = unsafe {
            bingpu_create(
                L as i32,
                H as i32,
                MH as i32,
                T as i32,
                m.d as i32,
                m.v as i32,
                b_max as i32,
                m.emb.rows as i32,
                i32::from(m.previous_keys),
                i32::from(m.attention_fallback),
                i32::from(m.rank_fallback),
                i32::from(m.self_attention_only),
                m.wa,
                m.attention_channels,
                l0.qkv.wnd,
                l0.ao.wnd,
                l0.m1.wnd,
                l0.m2.wnd,
                l0.qkv.sh,
                l0.ao.sh,
                l0.m1.sh,
                l0.m2.sh,
            )
        };
        let mut tr = Self {
            ptr,
            b_max,
            emb_ids: Vec::with_capacity(b_max * T),
            tgts: Vec::with_capacity(b_max * T),
            soft_rows: Vec::with_capacity(b_max * T),
        };
        tr.upload(m);
        if let Some(soft) = &m.soft {
            unsafe {
                bingpu_upload_soft_targets(
                    tr.ptr,
                    soft.pseudo_counts.as_ptr(),
                    soft.contexts.len() as i32,
                );
            }
        }
        tr
    }

    pub fn upload(&mut self, m: &Model) {
        unsafe {
            bingpu_upload_emb(self.ptr, m.emb.w.as_ptr() as *const u32);
            bingpu_upload_head(self.ptr, m.head.w.as_ptr() as *const u32, m.hb.as_ptr());
            for (li, ly) in m.layers.iter().enumerate() {
                bingpu_upload_layer(
                    self.ptr,
                    li as i32,
                    ly.qkv.b.w.as_ptr() as *const u32,
                    ly.qkv.th.as_ptr(),
                    ly.ao.b.w.as_ptr() as *const u32,
                    ly.ao.th.as_ptr(),
                    ly.m1.b.w.as_ptr() as *const u32,
                    ly.m1.th.as_ptr(),
                    ly.m2.b.w.as_ptr() as *const u32,
                    ly.m2.th.as_ptr(),
                    ly.att.as_ptr(),
                );
            }
        }
    }

    pub fn download(&self, m: &mut Model) {
        unsafe {
            bingpu_download_emb(self.ptr, m.emb.w.as_mut_ptr() as *mut u32);
            sync_signs(&mut m.emb);
            bingpu_download_head(self.ptr, m.head.w.as_mut_ptr() as *mut u32, m.hb.as_mut_ptr());
            sync_signs(&mut m.head);
            for (li, ly) in m.layers.iter_mut().enumerate() {
                bingpu_download_layer(
                    self.ptr,
                    li as i32,
                    ly.qkv.b.w.as_mut_ptr() as *mut u32,
                    ly.qkv.th.as_mut_ptr(),
                    ly.ao.b.w.as_mut_ptr() as *mut u32,
                    ly.ao.th.as_mut_ptr(),
                    ly.m1.b.w.as_mut_ptr() as *mut u32,
                    ly.m1.th.as_mut_ptr(),
                    ly.m2.b.w.as_mut_ptr() as *mut u32,
                    ly.m2.th.as_mut_ptr(),
                    ly.att.as_mut_ptr(),
                );
                sync_signs(&mut ly.qkv.b);
                sync_signs(&mut ly.ao.b);
                sync_signs(&mut ly.m1.b);
                sync_signs(&mut ly.m2.b);
            }
        }
    }

    fn prepare_batch(&mut self, m: &Model, tokens: &[u16], starts: &[usize], need_soft: bool) {
        self.emb_ids.clear();
        self.tgts.clear();
        self.soft_rows.clear();
        let dict = m.context_vocab.as_ref();
        for &st in starts {
            let seq = &tokens[st..st + T + 1];
            for p in 0..T {
                let id = match dict {
                    Some(d) => d.classes[d.row(seq, p)] as u32,
                    None => (m.embedding.address(seq, p, 0) / m.w) as u32,
                };
                self.emb_ids.push(id);
                self.tgts.push(seq[p + 1]);
                if need_soft {
                    if let Some(soft) = &m.soft {
                        self.soft_rows.push(soft.contexts.row(seq, p) as u32);
                    }
                }
            }
        }
    }

    pub fn eval(&mut self, m: &Model, tokens: &[u16], starts: &[usize]) -> f64 {
        let mut tot = 0.0;
        let scale = m.logit_scale();
        for chunk in starts.chunks(self.b_max) {
            self.prepare_batch(m, tokens, chunk, false);
            tot += unsafe {
                bingpu_eval_batch(
                    self.ptr,
                    chunk.len() as i32,
                    self.emb_ids.as_ptr(),
                    self.tgts.as_ptr(),
                    scale,
                )
            };
        }
        tot / (starts.len() * T) as f64
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        m: &Model,
        tokens: &[u16],
        starts: &[usize],
        dec: u32,
        r0_sched: f64,
        rb_sched: f64,
        head_rate_sched: f64,
        qkv_budget: bool,
        freeze_emb: bool,
        freeze_head: bool,
        freeze_body: bool,
        active_layer: Option<usize>,
        use_rownorm: i32,
        do_update: bool,
    ) -> (f64, u64) {
        assert!(starts.len() <= self.b_max);
        let has_soft = m.soft.is_some();
        self.prepare_batch(m, tokens, starts, has_soft);
        let (sr_ptr, soft_mass) = match &m.soft {
            Some(s) => (self.soft_rows.as_ptr(), i32::from(s.mass)),
            None => (std::ptr::null(), 0),
        };
        let mut flips = 0u64;
        let loss = unsafe {
            bingpu_train_step(
                self.ptr,
                starts.len() as i32,
                self.emb_ids.as_ptr(),
                self.tgts.as_ptr(),
                sr_ptr,
                soft_mass,
                m.logit_scale(),
                dec,
                r0_sched,
                rb_sched,
                head_rate_sched,
                i32::from(qkv_budget),
                i32::from(freeze_emb),
                i32::from(freeze_head),
                i32::from(freeze_body),
                active_layer.map_or(-1, |l| l as i32),
                use_rownorm,
                i32::from(do_update),
                &mut flips,
            )
        };
        (loss / (starts.len() * T) as f64, flips)
    }

    pub fn snapshot_layer(&self, li: usize) {
        unsafe { bingpu_snapshot_layer(self.ptr, li as i32) };
    }

    pub fn restore_layer(&self, li: usize) {
        unsafe { bingpu_restore_layer(self.ptr, li as i32) };
    }
}
