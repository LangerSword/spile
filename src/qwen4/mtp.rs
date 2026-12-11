//! One-step Qwen4 NextN draft. The proposer has independent KV history and
//! sees only committed input tokens and the preceding decoder residual.
use super::{attention, hc, moe, Hc, Qwen4Model};
use crate::{ops::rmsnorm, spec::AcceptStats};

pub(super) struct Draft {
    kv: attention::AttnCache,
    head: Hc,
    previous: Vec<f32>,
    pub stats: AcceptStats,
}
impl Draft {
    pub fn new(m: &Qwen4Model, ctx: usize, half: bool) -> Result<Self, &'static str> {
        let c = &m.cfg;
        let n = m.nextn.as_ref().ok_or("checkpoint has no NextN head")?;
        if c.n_nextn != 1
            || m.layers.last().is_none_or(|l| l.full.is_none())
            || n.enorm.len() != c.hidden
            || n.hnorm.len() != c.hidden * c.hc_count
            || n.eh_proj.cols() != 2 * c.hidden
            || n.eh_proj.rows() != c.hidden
        {
            return Err("unsupported NextN layout");
        }
        Ok(Self {
            kv: attention::AttnCache::for_layer(c, ctx, c.n_layers - 1, half),
            head: Hc {
                norm: n.hc_head_norm.clone(),
                down_inject: n.hc_head_down.clone(),
                up: n.hc_head_up.clone(),
            },
            previous: Vec::new(),
            stats: AcceptStats::new(),
        })
    }
    pub fn commit(&mut self, stream: Vec<f32>) {
        self.previous = stream;
    }
    pub fn propose(&mut self, m: &Qwen4Model, token: u32, project: bool) -> Option<u32> {
        if self.previous.is_empty() {
            return None;
        }
        let c = &m.cfg;
        let n = m.nextn.as_ref().unwrap();
        let layer = m.layers.last().unwrap();
        let h = c.hidden;
        let mut emb = vec![0.; h];
        m.token_embd.row(token as usize, &mut emb);
        let mut pair = vec![0.; 2 * h];
        rmsnorm(&emb, &n.enorm, c.eps, &mut pair[..h]);
        let mut hn = vec![0.; self.previous.len()];
        rmsnorm(&self.previous, &n.hnorm, c.eps, &mut hn);
        let mut stream = vec![0.; hn.len()];
        for (src, dst) in hn.chunks_exact(h).zip(stream.chunks_exact_mut(h)) {
            pair[h..].copy_from_slice(src);
            n.eh_proj.matvec(&pair, dst);
        }
        let x = hc::mix(c, &layer.hc_attn, &stream);
        let pos = self.kv.len();
        let y = attention::forward(c, layer.full.as_ref().unwrap(), &x, pos, &mut self.kv);
        // Only the attention cache must advance during prompt ingestion.
        if !project {
            return None;
        }
        stream = hc::apply(c, &layer.hc_attn, &stream, &y);
        let x = hc::mix(c, &layer.hc_ffn, &stream);
        let y = moe::forward(c, &layer.moe, &x);
        stream = hc::apply(c, &layer.hc_ffn, &stream, &y);
        let x = hc::mix(c, &self.head, &stream);
        let mut scores = vec![0.; c.vocab];
        m.output.matvec(&x, &mut scores);
        Some(crate::model::argmax(&scores) as u32)
    }
}
